"""Routed-expert and Dense Transformer pruning for LATTICE accuracy evaluation.

Supports explicit MoE Linear experts, stacked Qwen3 MoE expert layouts, and
standard Dense Transformer attention/FFN Linear projections.
Calibration collects dense-model activation energies, then applies masks.
"""
from dataclasses import dataclass
import re

import torch
from torch import nn

from evaluation.wanda.lib.hb_nm import (
    HybridBlockSparseConfig, build_hybrid_block_sparse_prune_mask, validate_hb_nm_shape,
)


@dataclass(frozen=True)
class Recipe:
    pattern: str = "hibnm"
    method: str = "wanda"
    sparsity: float = 0.25
    block_h: int = 64
    block_w: int = 64
    block_n: int = 1
    block_m: int = 2
    score: str = "max_row_squared"

    def validate(self):
        if self.method not in {"wanda", "magnitude", "sparsegpt"}:
            raise ValueError("method must be wanda, magnitude, or sparsegpt")
        if self.pattern not in {"dense", "hibnm", "unstructured", "2:4", "2:8"}:
            raise ValueError("unsupported pattern")
        if not 0 <= self.sparsity <= 1:
            raise ValueError("sparsity must be in [0, 1]")
        if self.pattern == "hibnm":
            if min(self.block_h, self.block_w, self.block_n, self.block_m) <= 0:
                raise ValueError("block dimensions/counts must be positive")
            if self.block_n > self.block_m or self.block_w % 4:
                raise ValueError("invalid HiBNM block configuration")
            expected = self.block_n / (2 * self.block_m)
        else:
            expected = {"dense": 0, "2:4": .5, "2:8": .75}.get(self.pattern)
        if expected is not None and abs(self.sparsity - expected) > 1e-9:
            raise ValueError(f"{self.pattern} requires sparsity={expected}")
        if self.score not in {"sum", "squared_sum", "max_row_squared"}:
            raise ValueError("unknown block score")


def make_mask(importance, recipe):
    """True means removed; 2:8 retains exactly TWO, not six, values per octet."""
    recipe.validate()
    if importance.ndim != 2 or not torch.isfinite(importance).all():
        raise ValueError("importance must be a finite 2-D matrix")
    if recipe.pattern == "hibnm":
        return build_hybrid_block_sparse_prune_mask(importance, HybridBlockSparseConfig(
            recipe.block_h, recipe.block_w, recipe.block_n, recipe.block_m, recipe.score))
    mask = torch.zeros_like(importance, dtype=torch.bool)
    if recipe.pattern == "dense":
        return mask
    if recipe.pattern in {"2:4", "2:8"}:
        width = int(recipe.pattern.split(":")[1])
        if importance.shape[1] % width:
            raise ValueError("input dimension must be divisible by N:M group width")
        groups = importance.reshape(importance.shape[0], -1, width)
        order = groups.argsort(dim=-1, stable=True)
        return torch.zeros_like(groups, dtype=torch.bool).scatter_(
            -1, order[..., :width - 2], True).reshape_as(importance)
    count = int(importance.shape[1] * recipe.sparsity)
    return mask.scatter_(1, importance.argsort(dim=1, stable=True)[:, :count], True)


@dataclass
class Target:
    name: str
    weight: torch.Tensor
    energy: torch.Tensor | None = None
    tokens: int = 0

    def observe(self, x):
        x = x.detach().reshape(-1, x.shape[-1]).float()
        energy = x.square().sum(0)
        self.energy = energy if self.energy is None else self.energy + energy
        self.tokens += x.shape[0]


def expert_targets(model, collect=False):
    """Return weight views and removable hooks; reject unknown layouts."""
    targets, handles = [], []
    try:
        for name, module in model.named_modules():
            if not name.endswith("mlp.experts"):
                continue
            if isinstance(module, nn.ModuleList):
                for index, expert in enumerate(module):
                    for projection in ("gate_proj", "up_proj", "down_proj"):
                        linear = getattr(expert, projection, None)
                        if not isinstance(linear, nn.Linear):
                            raise ValueError(f"unsupported expert projection: {name}.{index}.{projection}")
                        target = Target(f"{name}.{index}.{projection}", linear.weight)
                        targets.append(target)
                        if collect:
                            handles.append(linear.register_forward_pre_hook(
                                lambda mod, args, t=target: t.observe(args[0])))
            elif all(isinstance(getattr(module, p, None), nn.Parameter)
                     for p in ("gate_up_proj", "down_proj")):
                gate_up, down = module.gate_up_proj, module.down_proj
                if (gate_up.ndim != 3 or down.ndim != 3 or
                    gate_up.shape[0] != down.shape[0] or
                    gate_up.shape[1] != 2 * down.shape[2] or
                    gate_up.shape[2] != down.shape[1]):
                    raise ValueError(f"unsupported stacked expert axes: {name}")
                pairs = []
                for index in range(gate_up.shape[0]):
                    gate, up = gate_up[index].chunk(2, dim=0)
                    group = [Target(f"{name}.{index}.{p}", w) for p, w in
                             (("gate_proj", gate), ("up_proj", up), ("down_proj", down[index]))]
                    targets.extend(group)
                    pairs.append(group)
                if collect:
                    def observe(mod, args, kwargs, pairs=pairs):
                        hidden = args[0] if args else kwargs["hidden_states"]
                        indices = args[1] if len(args) > 1 else kwargs["top_k_index"]
                        hidden = hidden.reshape(-1, hidden.shape[-1])
                        if indices.ndim != 2 or indices.shape[0] != hidden.shape[0]:
                            raise ValueError("unsupported stacked expert routing signature")
                        for index, (gate, up, down) in enumerate(pairs):
                            rows = torch.where(indices == index)[0]
                            if rows.numel():
                                x = hidden[rows]
                                gate.observe(x)
                                up.observe(x)
                                intermediate = mod.act_fn(nn.functional.linear(x, gate.weight))
                                intermediate = intermediate * nn.functional.linear(x, up.weight)
                                down.observe(intermediate)
                    handles.append(module.register_forward_pre_hook(observe, with_kwargs=True))
            else:
                raise ValueError(f"unsupported routed expert container: {name}")
        if not targets:
            raise ValueError("no routed expert weights found; refusing a no-op prune")
        return targets, handles
    except Exception:
        for handle in handles:
            handle.remove()
        raise


DENSE_MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
DENSE_ATTN_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
TARGET_SCOPES = ("auto", "moe_experts", "dense_all", "dense_mlp")
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _extract_layer_index(name: str):
    m = _LAYER_INDEX_RE.search(name)
    return int(m.group(1)) if m else None


def _skipped_layer_indices(model, skip_first_layers=0, skip_last_layers=0):
    if skip_first_layers < 0 or skip_last_layers < 0:
        raise ValueError("skip_first_layers and skip_last_layers must be non-negative")
    if not skip_first_layers and not skip_last_layers:
        return set()
    layer_ids = sorted({
        idx for name, _ in model.named_modules()
        if (idx := _extract_layer_index(name)) is not None
    })
    skipped = set()
    if skip_first_layers:
        skipped.update(layer_ids[:skip_first_layers])
    if skip_last_layers:
        skipped.update(layer_ids[-skip_last_layers:])
    return skipped


def dense_targets(model, collect=False, include_attn=True, skip_first_layers=0, skip_last_layers=0):
    """Return Dense Transformer Linear weight views and removable hooks."""
    allowed = set(DENSE_MLP_PROJECTIONS)
    if include_attn:
        allowed.update(DENSE_ATTN_PROJECTIONS)
    skipped_layers = _skipped_layer_indices(model, skip_first_layers, skip_last_layers)
    targets, handles = [], []
    try:
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in allowed:
                continue
            # Never prune MoE routed/shared experts or embedding/head layers here.
            if ".experts." in name or "shared_expert" in name or leaf in {"lm_head", "embed_tokens"}:
                continue
            layer_idx = _extract_layer_index(name)
            if layer_idx is not None and layer_idx in skipped_layers:
                continue
            target = Target(name, module.weight)
            targets.append(target)
            if collect:
                handles.append(module.register_forward_pre_hook(
                    lambda mod, args, t=target: t.observe(args[0])))
        if not targets:
            raise ValueError("no dense transformer linear weights found; refusing a no-op prune")
        return targets, handles
    except Exception:
        for handle in handles:
            handle.remove()
        raise


def select_targets(model, collect=False, target_scope="auto", skip_first_layers=0, skip_last_layers=0):
    """Select MoE routed-expert or Dense Transformer linear pruning targets."""
    if target_scope not in TARGET_SCOPES:
        raise ValueError(f"unknown target_scope {target_scope!r}; expected one of {TARGET_SCOPES}")
    if target_scope == "moe_experts":
        return expert_targets(model, collect)
    if target_scope == "dense_all":
        return dense_targets(model, collect, include_attn=True,
                             skip_first_layers=skip_first_layers, skip_last_layers=skip_last_layers)
    if target_scope == "dense_mlp":
        return dense_targets(model, collect, include_attn=False,
                             skip_first_layers=skip_first_layers, skip_last_layers=skip_last_layers)
    has_moe = any(name.endswith("mlp.experts") for name, _ in model.named_modules())
    if has_moe:
        return expert_targets(model, collect)
    return dense_targets(model, collect, include_attn=True,
                         skip_first_layers=skip_first_layers, skip_last_layers=skip_last_layers)


@torch.no_grad()
def _sparsegpt_prune_linear(weight: torch.Tensor, H: torch.Tensor, recipe: Recipe, percdamp: float = 0.01):
    """Apply SparseGPT (Cholesky H^-1 + column error compensation) with HiBNM/2:4/unstructured mask."""
    orig_dtype = weight.dtype
    device = weight.device
    W = weight.detach().float().clone()
    rows, cols = W.shape
    H = H.to(device=device, dtype=torch.float32)
    dead = torch.diag(H) == 0
    if dead.any():
        H[dead, dead] = 1.0
        W[:, dead] = 0.0
    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(cols, device=device)
    H[diag_idx, diag_idx] += damp
    # Robust Cholesky with progressive damping fallback if ill-conditioned
    for scale in (1.0, 10.0, 100.0):
        try:
            L = torch.linalg.cholesky(H)
            Hinv = torch.cholesky_inverse(L)
            del L
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            H[diag_idx, diag_idx] += damp * scale
    else:
        raise RuntimeError("SparseGPT Hessian Cholesky failed even after extra damping")
    del H

    blocksize = (recipe.block_m * recipe.block_w) if recipe.pattern == "hibnm" else 128
    masked_total = 0
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Hinv1 = Hinv[i1:i2, i1:i2]
        diag_inv = torch.diag(Hinv1).clamp_min(1e-12)
        # build_hybrid_block_sparse_prune_mask squares importance for squared_sum/max_row_squared,
        # so passing |W| / Hinv_jj yields exact OBD/SparseGPT squared error W^2 / Hinv_jj^2.
        imp1 = W1.abs() / diag_inv.unsqueeze(0)
        mask1 = make_mask(imp1, recipe)
        masked_total += int(mask1.sum().item())
        Err1 = torch.zeros_like(W1)
        for col in range(cnt):
            w = W1[:, col]
            d = Hinv1[col, col]
            q = torch.where(mask1[:, col], torch.zeros_like(w), w)
            err = (w - q) / d
            Err1[:, col] = err
            if col + 1 < cnt:
                W1[:, col + 1:] -= err.unsqueeze(1) * Hinv1[col, col + 1:].unsqueeze(0)
            W1[:, col] = q
        W[:, i1:i2] = W1
        if i2 < cols:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    weight.copy_(W.to(dtype=orig_dtype))
    del W, Hinv
    return masked_total


@torch.no_grad()
def _prune_model_sparsegpt(model, recipe, calibration, target_scope="dense_mlp",
                           skip_first_layers=0, skip_last_layers=0):
    """Sequential layer-wise SparseGPT (H^-1 + error compensation) for Dense Transformer layers."""
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise ValueError("sparsegpt sequential pruning requires model.model.layers")
    layers = model.model.layers
    skipped = _skipped_layer_indices(model, skip_first_layers, skip_last_layers)
    allowed = set(DENSE_MLP_PROJECTIONS)
    if target_scope in {"auto", "dense_all"}:
        allowed.update(DENSE_ATTN_PROJECTIONS)

    # Capture inputs to layer 0 once using calibration batches
    captured = []
    class _Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, hidden_states, *args, **kwargs):
            captured.append((hidden_states.detach().cpu(), {
                k: (v.detach().cpu() if torch.is_tensor(v) else
                    tuple(t.detach().cpu() if torch.is_tensor(t) else t for t in v) if isinstance(v, tuple) else v)
                for k, v in kwargs.items()
            }))
            raise StopIteration

    orig_layer0 = layers[0]
    layers[0] = _Catcher(orig_layer0)
    use_cache = model.config.use_cache
    model.config.use_cache = False
    try:
        for batch in calibration:
            try:
                model(**batch)
            except StopIteration:
                pass
    finally:
        layers[0] = orig_layer0
        model.config.use_cache = use_cache

    if not captured:
        raise ValueError("sparsegpt received no calibration batches")

    def _to_dev(obj, dev):
        if torch.is_tensor(obj):
            return obj.to(dev)
        if isinstance(obj, tuple):
            return tuple(_to_dev(x, dev) for x in obj)
        if isinstance(obj, dict):
            return {k: _to_dev(v, dev) for k, v in obj.items()}
        return obj

    records = []
    for layer_idx, layer in enumerate(layers):
        dev = next(layer.parameters()).device
        if layer_idx in skipped:
            new_captured = []
            for h_cpu, kw_cpu in captured:
                out = layer(h_cpu.to(dev), **_to_dev(kw_cpu, dev))
                h_out = out[0] if isinstance(out, tuple) else out
                new_captured.append((h_out.detach().cpu(), kw_cpu))
            captured = new_captured
            continue

        # Collect target linears in this layer (grouped into sequential stages: attn -> gate/up -> down)
        linears = [
            (f"model.layers.{layer_idx}.{sub_name}", mod)
            for sub_name, mod in layer.named_modules()
            if isinstance(mod, nn.Linear) and sub_name.rsplit(".", 1)[-1] in allowed
        ]
        # Stage 1: gate_proj & up_proj (and attn if enabled) before down_proj so down_proj sees updated activations
        stage1 = [(n, m) for n, m in linears if not n.endswith(".down_proj")]
        stage2 = [(n, m) for n, m in linears if n.endswith(".down_proj")]
        for stage in (stage1, stage2):
            if not stage:
                continue
            hessians = {}
            nsamples = {}
            handles = []
            for name, mod in stage:
                k_dim = mod.weight.shape[1]
                hessians[name] = torch.zeros((k_dim, k_dim), device=dev, dtype=torch.float32)
                nsamples[name] = 0
                def _hook(module, inp, _name=name):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                    n_tok = x.shape[0]
                    hessians[_name].addmm_(x.t(), x, beta=1.0, alpha=2.0)
                    nsamples[_name] += n_tok
                handles.append(mod.register_forward_pre_hook(_hook))
            try:
                for h_cpu, kw_cpu in captured:
                    layer(h_cpu.to(dev), **_to_dev(kw_cpu, dev))
            finally:
                for h in handles:
                    h.remove()
            for name, mod in stage:
                n_tok = max(nsamples[name], 1)
                H = hessians.pop(name)
                H.div_(n_tok)
                if recipe.pattern == "hibnm":
                    validate_hb_nm_shape(mod.weight.shape, HybridBlockSparseConfig(
                        recipe.block_h, recipe.block_w, recipe.block_n, recipe.block_m, recipe.score))
                masked = _sparsegpt_prune_linear(mod.weight, H, recipe)
                records.append({
                    "name": name, "shape": list(mod.weight.shape),
                    "parameters": mod.weight.numel(), "masked": masked,
                    "zeros": int((mod.weight == 0).sum()), "calibration_tokens": n_tok,
                    "magnitude_fallback": False,
                })
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Propagate pruned layer outputs to next layer
        new_captured = []
        for h_cpu, kw_cpu in captured:
            out = layer(h_cpu.to(dev), **_to_dev(kw_cpu, dev))
            h_out = out[0] if isinstance(out, tuple) else out
            new_captured.append((h_out.detach().cpu(), kw_cpu))
        captured = new_captured

    return records


@torch.no_grad()
def prune_model(model, recipe, calibration=(), uncalibrated="error", target_scope="auto",
                skip_first_layers=0, skip_last_layers=0):
    recipe.validate()
    if uncalibrated not in {"error", "magnitude"}:
        raise ValueError("unknown uncalibrated-expert policy")
    if recipe.method == "sparsegpt" and recipe.pattern != "dense":
        return _prune_model_sparsegpt(
            model, recipe, calibration,
            target_scope=target_scope,
            skip_first_layers=skip_first_layers,
            skip_last_layers=skip_last_layers,
        )
    collect = recipe.method == "wanda" and recipe.pattern != "dense"
    targets, handles = select_targets(
        model, collect, target_scope=target_scope,
        skip_first_layers=skip_first_layers, skip_last_layers=skip_last_layers,
    )
    use_cache = model.config.use_cache
    try:
        model.config.use_cache = False
        if collect:
            for batch in calibration:
                model(**batch)
    finally:
        model.config.use_cache = use_cache
        for handle in handles:
            handle.remove()
    # Check every target before modifying any weights.
    missing = [t.name for t in targets if collect and not t.tokens]
    if missing and uncalibrated == "error":
        raise ValueError(f"{len(missing)} projections received no calibration tokens: {missing[:3]}")
    for target in targets:
        if recipe.pattern == "hibnm":
            validate_hb_nm_shape(target.weight.shape, HybridBlockSparseConfig(
                recipe.block_h, recipe.block_w, recipe.block_n, recipe.block_m, recipe.score))
        if recipe.pattern in {"2:4", "2:8"} and target.weight.shape[1] % int(recipe.pattern[-1]):
            raise ValueError("input dimension must be divisible by N:M group width")
        if not torch.isfinite(target.weight).all() or (target.energy is not None and not torch.isfinite(target.energy).all()):
            raise ValueError(f"nonfinite weights or activation energy: {target.name}")
    records = []
    for target in targets:
        importance = target.weight.detach().abs().float()
        if collect and target.tokens:
            importance *= target.energy.sqrt().unsqueeze(0)
        mask = make_mask(importance, recipe)
        target.weight.masked_fill_(mask, 0)
        records.append({"name": target.name, "shape": list(target.weight.shape),
                        "parameters": target.weight.numel(), "masked": int(mask.sum()),
                        "zeros": int((target.weight == 0).sum()), "calibration_tokens": target.tokens,
                        "magnitude_fallback": collect and not target.tokens})
    return records
