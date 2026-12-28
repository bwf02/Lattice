#!/usr/bin/env python3
"""Reconstructed routed-MoE accuracy workflow. See ACCURACY_REPRODUCTION.md."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.accuracy_io import digest, partition, scores_from_tasks, write_json


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Local checkpoint directory")
    p.add_argument("--output", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--sparsity-type", choices=["dense", "hibnm", "hybrid_block_sparse", "unstructured", "2:4", "2:8"], default="dense")
    p.add_argument("--sparsity-ratio", type=float)
    p.add_argument("--prune-method", choices=["wanda", "magnitude", "sparsegpt"], default="wanda")
    p.add_argument("--target-scope", choices=["auto", "moe_experts", "dense_all", "dense_mlp"], default="auto",
                   help="Which linear projections to prune (auto selects MoE experts if present, else Dense attn+FFN)")
    p.add_argument("--skip-first-layers", type=int, default=0,
                   help="Keep the first N transformer decoder layers dense (unpruned)")
    p.add_argument("--skip-last-layers", type=int, default=0,
                   help="Keep the last N transformer decoder layers dense (unpruned)")
    p.add_argument("--block-h", type=int, default=64)
    p.add_argument("--block-w", type=int, default=64)
    p.add_argument("--block-n", type=int, default=1)
    p.add_argument("--block-m", type=int, default=2)
    p.add_argument("--hybrid-block-score", choices=["sum", "squared_sum", "max_row_squared"], default="max_row_squared")
    p.add_argument("--nsamples", type=int, default=32)
    p.add_argument("--calibration-length", type=int, default=2048)
    p.add_argument("--calibration-file", help="Train-only JSON/Parquet with a text column")
    p.add_argument("--uncalibrated", choices=["error", "magnitude"], default="error")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--device-map", default="auto")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--save-model")
    p.add_argument("--prune-only", action="store_true")
    p.add_argument("--skip-pruning", action="store_true")
    p.add_argument("--tasks", nargs="+", choices=["gsm8k", "math500", "mmlu", "asdiv"], default=["gsm8k", "math500", "mmlu", "asdiv"])
    p.add_argument("--task-config-dir", help="Optional lm-eval YAML task overrides (e.g. local datasets)")
    p.add_argument("--batch-size", default="1")
    p.add_argument("--backend", choices=["hf", "sglang"], default="hf",
                   help="Evaluation backend: hf (in-process Transformers HFLM) or sglang (OpenAI-compatible SGLang server)")
    p.add_argument("--sglang-url", default="http://127.0.0.1:30000",
                   help="Base URL of running SGLang server when --backend sglang is used")
    p.add_argument("--sglang-model", help="Served model name for SGLang /v1/completions (defaults to --model)")
    p.add_argument("--sglang-concurrency", type=int, default=32,
                   help="Max concurrent requests to SGLang server")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--limit", type=int, help="Global per-leaf-task smoke limit, before sharding")
    p.add_argument("--save-samples", action="store_true")
    p.add_argument("--ppl-file", help="Optional WikiText-2 test Parquet, text column")
    p.add_argument("--eval-ppl", action="store_true",
                   help="Evaluate WikiText-2 test PPL (uses --ppl-file if set, else HF wikitext-2-raw-v1 test split)")
    p.add_argument("--ppl-json", help="Optional Stage-1 JSON containing a precomputed 'ppl' object to attach in --backend sglang")
    p.add_argument("--ppl-max-length", type=int, default=2048)
    p.add_argument("--save-kl-ref", help="Optional directory to save Dense reference log-probs for exact KL divergence")
    p.add_argument("--kl-ref-dir", help="Optional directory of Dense reference log-probs to compute exact KL(p_dense || p_pruned)")
    p.add_argument("--kl-windows", type=int, default=8, help="Number of WikiText-2 test windows used for exact KL divergence")
    args = p.parse_args(argv)
    partition(0, args.shard_index, args.num_shards)
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if args.ppl_max_length < 2:
        p.error("--ppl-max-length must be >= 2")
    if args.sglang_concurrency < 1:
        p.error("--sglang-concurrency must be positive")
    if args.prune_only and args.num_shards != 1:
        p.error("--prune-only requires a single process")
    if args.prune_only and not args.save_model and not (args.sparsity_type == "dense" and (args.ppl_file or args.eval_ppl)):
        p.error("--prune-only requires --save-model (unless --sparsity-type dense with --eval-ppl/--ppl-file)")
    if args.prune_only and args.backend != "hf":
        p.error("--prune-only requires --backend hf")
    if args.backend == "sglang" and not args.skip_pruning and args.sparsity_type != "dense":
        p.error("--backend sglang requires a dense model or a pre-pruned checkpoint with --skip-pruning")
    if args.backend == "sglang" and (args.ppl_file or args.eval_ppl):
        p.error("compute WikiText-2 PPL in --backend hf (e.g. during --prune-only --eval-ppl), not --backend sglang")
    if args.num_shards > 1 and not args.skip_pruning and args.sparsity_type != "dense":
        p.error("prune once, save, then use --skip-pruning on every evaluation shard")
    if args.save_model and args.num_shards > 1:
        p.error("evaluation shards must not write a shared checkpoint")
    return args


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_files(path):
    root = Path(path)
    files = sorted(p for p in root.iterdir() if p.is_file() and
                   (p.suffix in {".safetensors", ".bin", ".json", ".model", ".txt", ".jinja"})
                   and p.name != "lattice_pruning.json")
    if not (root / "config.json").is_file() or not any(p.suffix in {".bin", ".safetensors"} for p in files):
        raise ValueError("--model must be a complete local HF checkpoint")
    return {p.name: file_hash(p) for p in files}


def task_group(name):
    if name.startswith("mmlu_"):
        return "mmlu"
    return {"minerva_math500": "math500", "asdiv_cot_llama": "asdiv"}.get(name, name)


def task_metric(group):
    return {"gsm8k": "exact_match,strict-match", "math500": "math_verify,none",
            "mmlu": "acc,none", "asdiv": "exact_match,strict-match"}[group]


def build_lm(model, tokenizer, args):
    backend = getattr(args, "backend", "hf")
    if backend == "sglang":
        from lm_eval.models.openai_completions import LocalCompletionsAPI
        base_url = args.sglang_url.rstrip("/")
        if not base_url.endswith("/v1/completions"):
            base_url = f"{base_url}/v1/completions"
        return LocalCompletionsAPI(
            model=args.sglang_model or str(args.model),
            base_url=base_url,
            tokenizer=str(args.model),
            tokenizer_backend="huggingface",
            num_concurrent=args.sglang_concurrency,
            max_retries=5,
            tokenized_requests=False,
        )
    from lm_eval.models.huggingface import HFLM
    return HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size)


def evaluate_tasks(model, tokenizer, args):
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager, get_task_dict
    if "samples" not in inspect.signature(simple_evaluate).parameters:
        raise RuntimeError("lm-eval version lacks explicit sample-index selection")
    task_aliases = {"math500": "minerva_math500", "asdiv": "asdiv_cot_llama"}
    names = [task_aliases.get(t, t) for t in args.tasks]
    tree = get_task_dict(names, task_manager=TaskManager(include_path=args.task_config_dir))
    leaves = {}
    def visit(branch):
        for key, task in branch.items():
            if isinstance(task, dict):
                visit(task)
            else:
                if isinstance(task, tuple):
                    task = task[-1]
                leaves[str(task.config.task)] = task
    visit(tree)
    lm = build_lm(model, tokenizer, args)
    records, samples = {}, {}
    for name, task in sorted(leaves.items()):
        group = task_group(name)
        metric = task_metric(group)
        # Fix few-shot settings explicitly; never use test samples for few-shot context.
        fewshot = {"gsm8k": 5, "mmlu": 5, "math500": 4, "asdiv": 8}.get(group, 0)
        task.set_config("num_fewshot", fewshot)
        if group == "asdiv":
            gen_kwargs = dict(getattr(task.config, "generation_kwargs", None) or {})
            until = list(gen_kwargs.get("until") or [])
            for stop in ("\n\n", "Given the following problem"):
                if stop not in until:
                    until.append(stop)
            gen_kwargs["until"] = until
            task.set_config("generation_kwargs", gen_kwargs)
        if fewshot:
            from lm_eval.api.samplers import FirstNSampler
            fewshot_docs = list(task.fewshot_docs())
            if len(fewshot_docs) < fewshot:
                raise ValueError(f"{name}: insufficient few-shot examples")
            task.sampler = FirstNSampler(fewshot_docs)
        docs = task.eval_docs
        total = min(len(docs), args.limit) if args.limit else len(docs)
        ids = partition(total, args.shard_index, args.num_shards)
        # Hash content, not just length; changed datasets must not merge silently.
        dataset_digest = digest([docs[i] for i in range(total)])
        config_digest = digest({"task": task.config.to_dict(),
            "fewshot_policy": "first_n", "fewshot_examples": fewshot_docs[:fewshot] if fewshot else []})
        score_sum = 0.
        if ids:  # An empty samples list means ALL documents in some harness versions.
            result = simple_evaluate(model=lm, tasks=[task], samples={name: ids},
                bootstrap_iters=0, log_samples=True, random_seed=args.seed,
                numpy_random_seed=args.seed, torch_random_seed=args.seed,
                fewshot_random_seed=args.seed, confirm_run_unsafe_code=False)
            observed = result["samples"][name]
            if observed and isinstance(observed[0], dict) and "doc_id" in observed[0]:
                observed_count = len({s["doc_id"] for s in observed})
            else:
                observed_count = len(observed)
            if observed_count != len(ids):
                raise ValueError(
                    f"{name}: evaluated sample count mismatch ({observed_count} vs {len(ids)})"
                )
            score = float(result["results"][name][metric])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"{name}: invalid accuracy")
            score_sum = score * len(ids)
            if args.save_samples:
                samples[name] = {"source_ids": ids, "harness_samples": observed}
        records[name] = {"group": group, "metric": metric, "ids": ids,
            "total": total, "count": len(ids), "sum": score_sum,
            "dataset_digest": dataset_digest, "config_digest": config_digest}
    if not records:
        raise ValueError("no evaluation tasks resolved")
    return records, samples


def evaluate_ppl(model, tokenizer, args):
    import torch
    import torch.nn.functional as F
    from datasets import Dataset, load_dataset
    if args.ppl_file:
        data = Dataset.from_parquet(args.ppl_file)
    else:
        data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids
    windows = [ids[:, i:i + args.ppl_max_length] for i in range(0, ids.shape[1], args.ppl_max_length)]
    windows = [w for w in windows if w.shape[1] > 1]
    selected = partition(len(windows), args.shard_index, args.num_shards)
    nll, tokens = 0., 0
    kl_sum, kl_tokens = 0., 0
    save_kl = Path(args.save_kl_ref) if getattr(args, "save_kl_ref", None) else None
    kl_ref = Path(args.kl_ref_dir) if getattr(args, "kl_ref_dir", None) else None
    kl_limit = getattr(args, "kl_windows", 8)
    if save_kl:
        save_kl.mkdir(parents=True, exist_ok=True)
    device = model.get_input_embeddings().weight.device
    with torch.inference_mode():
        for index in selected:
            window = windows[index].to(device)
            predicted = window.shape[1] - 1
            out = model(window, labels=window)
            nll += float(out.loss) * predicted
            tokens += predicted
            if index < kl_limit and (save_kl or kl_ref):
                shift_logits = out.logits[:, :-1, :]
                del out
                if save_kl:
                    chunks = []
                    for s in range(0, predicted, 256):
                        chunks.append(F.log_softmax(shift_logits[:, s:s + 256, :].float(), dim=-1).to(torch.float16).cpu())
                    torch.save(torch.cat(chunks, dim=1), save_kl / f"win_{index}.pt")
                    del chunks
                if kl_ref:
                    ref_cpu = torch.load(kl_ref / f"win_{index}.pt", map_location="cpu")
                    for s in range(0, predicted, 256):
                        lp = F.log_softmax(shift_logits[:, s:s + 256, :].float(), dim=-1)
                        rlp = ref_cpu[:, s:s + 256, :].to(device=device, dtype=torch.float32)
                        kl_sum += float((rlp.exp() * (rlp - lp)).sum().item())
                        del lp, rlp
                    del ref_cpu
                    kl_tokens += predicted
                del shift_logits
            else:
                del out
    res = {"nll": nll, "tokens": tokens, "value": math.exp(nll/tokens) if tokens else None,
           "total_windows": len(windows), "ids": selected}
    if kl_tokens:
        res["kl_div"] = kl_sum / kl_tokens
        res["kl_tokens"] = kl_tokens
        res["kl_windows"] = min(kl_limit, len(selected))
    return res


def main():
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from evaluation.data import calibration_batches
    from evaluation.pruning import Recipe, prune_model
    set_seed(args.seed)
    pattern = "hibnm" if args.sparsity_type == "hybrid_block_sparse" else args.sparsity_type
    default_ratio = {"dense": 0., "2:4": .5, "2:8": .75, "unstructured": .25,
                     "hibnm": args.block_n / (2 * args.block_m) if args.block_m else -1}[pattern]
    recipe = Recipe(pattern, args.prune_method, args.sparsity_ratio if args.sparsity_ratio is not None else default_ratio,
                    args.block_h, args.block_w, args.block_n, args.block_m, args.hybrid_block_score)
    recipe.validate()
    source_files = checkpoint_files(args.model)
    manifest_path = Path(args.model) / "lattice_pruning.json"
    manifest = None
    if args.skip_pruning:
        if not manifest_path.is_file():
            raise ValueError("--skip-pruning requires a lattice_pruning.json export manifest")
        manifest = json.loads(manifest_path.read_text())
        if manifest["files"] != source_files:
            raise ValueError("checkpoint content differs from pruning manifest")
    elif manifest_path.exists() and pattern != "dense":
        raise ValueError("checkpoint already pruned; use --skip-pruning to avoid double pruning")
    elif manifest_path.exists():
        raise ValueError("a pruned checkpoint cannot be evaluated as dense")
    if args.backend == "sglang":
        model, tokenizer = None, None
        if not args.skip_pruning:
            manifest = {"schema_version": 2, "recipe": asdict(recipe),
                        "target_scope": args.target_scope, "source_files": source_files,
                        "calibration": None, "projections": []}
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
            device_map=args.device_map, attn_implementation="eager", trust_remote_code=args.trust_remote_code)
        if hasattr(model, "set_experts_implementation"):
            model.set_experts_implementation("eager")
        model.eval()
        calibration_digest = hashlib.sha256()
        def calibration():
            batches = calibration_batches(tokenizer, samples=args.nsamples, length=args.calibration_length,
                seed=args.seed, device=model.get_input_embeddings().weight.device, path=args.calibration_file)
            for batch in batches:
                calibration_digest.update(batch["input_ids"].cpu().numpy().tobytes())
                yield batch
        if not args.skip_pruning:
            import time as _time
            t_prune0 = _time.perf_counter()
            records = prune_model(
                model, recipe, calibration(), args.uncalibrated,
                target_scope=args.target_scope,
                skip_first_layers=args.skip_first_layers,
                skip_last_layers=args.skip_last_layers,
            )
            pruning_wall_s = round(_time.perf_counter() - t_prune0, 2)
            manifest = {"schema_version": 2, "recipe": asdict(recipe),
                "target_scope": args.target_scope,
                "skip_first_layers": args.skip_first_layers,
                "skip_last_layers": args.skip_last_layers,
                "pruning_wall_s": pruning_wall_s,
                "source_files": source_files,
                "calibration": {"samples": args.nsamples, "length": args.calibration_length,
                    "seed": args.seed, "token_digest": calibration_digest.hexdigest(),
                    "uncalibrated": args.uncalibrated}, "projections": records}
            if args.save_model:
                target = Path(args.save_model)
                if target.exists() and any(target.iterdir()):
                    raise ValueError("save directory must be empty; refusing to overwrite checkpoint")
                model.save_pretrained(target, safe_serialization=True)
                tokenizer.save_pretrained(target)
                manifest["files"] = checkpoint_files(target)
                write_json(target / "lattice_pruning.json", manifest)
        if args.prune_only:
            out_payload = dict(manifest)
            if args.ppl_file or args.eval_ppl:
                out_payload["ppl"] = evaluate_ppl(model, tokenizer, args)
            write_json(args.output, out_payload)
            return
    versions = {p: importlib.metadata.version(p) for p in ("torch", "transformers", "lm_eval", "datasets")}
    protocol = {"checkpoint_digest": digest(manifest), "dtype": args.dtype, "seed": args.seed,
        "backend": args.backend, "tasks": sorted(set(args.tasks)), "limit": args.limit,
        "versions": versions, "batch_size": args.batch_size, "chat_template": False,
        "fewshot_policy": "first_n",
        "ppl_digest": file_hash(args.ppl_file) if args.ppl_file else ("wikitext-2-raw-v1:test" if args.eval_ppl else None),
        "ppl_max_length": args.ppl_max_length}
    tasks, samples = evaluate_tasks(model, tokenizer, args)
    ppl_payload = None
    if args.ppl_file or args.eval_ppl:
        ppl_payload = evaluate_ppl(model, tokenizer, args)
    elif args.ppl_json:
        ppl_payload = json.loads(Path(args.ppl_json).read_text()).get("ppl")
    result = {"schema_version": 2, "label": args.label, "protocol": protocol,
        "num_shards": args.num_shards, "shard_index": args.shard_index,
        "pruning": manifest, "tasks": tasks, "scores": scores_from_tasks(tasks),
        "ppl": ppl_payload}
    write_json(args.output, result)
    if args.save_samples:
        write_json(Path(args.output).with_suffix(".samples.json"), samples)
    print(json.dumps(result["scores"], indent=2))


if __name__ == "__main__":
    main()
