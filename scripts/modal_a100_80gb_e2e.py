"""Modal A100-80GB (1x TP1 / 4x TP4) E2E Benchmark App for LATTICE.

Covers ONLY the 3 models that OOM on Colab A100-40GB:
  - Stage A (1x A100-80GB, TP1):
      1. qwen3_32b      (Dense, 32.8B)  -> Qwen/Qwen3-32B
      2. qwen3_30b_a3b  (MoE,   30.5B)  -> Qwen/Qwen3-30B-A3B
  - Stage B (4x A100-80GB, TP4):
      3. llama4_scout   (MoE,  109B)    -> unsloth/Llama-4-Scout-17B-16E-Instruct

Usage (always via /Users/buwf/.local/bin/modal):
  # Step 1: Cheap CPU download + Tile-Aligned HiBNM export (0 GPU cost!)
  modal run modal_a100_80gb_e2e.py --action prepare --model qwen3_32b
  # Step 2: Run E2E benchmark on A100-80GB (1x or 4x)
  modal run modal_a100_80gb_e2e.py --action bench --model qwen3_32b
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "lattice-a100-80gb-e2e"
VOL_NAME = "lattice-a100-80g-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

MODEL_SPECS = {
    "qwen3_32b": {
        "repo_id": "Qwen/Qwen3-32B",
        "model_type": "dense",
        "tp_size": 1,
        "mem_frac": 0.85,
        "include_shared_expert": False,
        "trust_remote_code": False,
        "gpu_tier": "1x80gb",
    },
    "qwen3_30b_a3b": {
        "repo_id": "Qwen/Qwen3-30B-A3B",
        "model_type": "moe",
        "tp_size": 1,
        "mem_frac": 0.85,
        "include_shared_expert": False,
        "trust_remote_code": False,
        "gpu_tier": "1x80gb",
    },
    "llama4_scout": {
        "repo_id": "unsloth/Llama-4-Scout-17B-16E-Instruct",
        "model_type": "moe",
        "tp_size": 4,
        "mem_frac": 0.85,
        "include_shared_expert": True,
        "trust_remote_code": False,
        "gpu_tier": "4x80gb",
    },
}

# Lightweight CPU image for downloading HF weights and exporting HiBNM checkpoints (no GPU cost)
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch==2.8.0",
        "safetensors",
        "huggingface_hub>=0.26.0",
        "hf_transfer",
        "numpy",
        "transformers>=4.51.0",
    )
    .run_commands(
        "git clone --depth 1 -b feat/dense-accuracy-eval https://github.com/bwf02/Lattice.git /workspace/Lattice",
        "git clone --depth 1 -b feat/unified-sglang-api https://github.com/bwf02/SparseGEMM.git /workspace/SparseGEMM",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/workspace/Lattice:/workspace/SparseGEMM"})
)

# Full CUDA 13.0 devel GPU image matching sglang/python/pyproject.toml (torch==2.11.0, cu13)
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential", "cmake", "ninja-build", "curl", "libnuma-dev")
    .pip_install("uv", "packaging", "wheel", "setuptools", "ninja", "cmake", "pybind11", "hf_transfer")
    .run_commands(
        # Layer 1: SGLang + CUDA 13 dependencies (cached across SparseGEMM rebuilds)
        "git clone --depth 1 -b feat/dense-ampere-sparse-gemm https://github.com/bwf02/sglang.git /workspace/sglang",
        "sed -i '/setuptools-rust.ext-modules/,+3d' /workspace/sglang/python/pyproject.toml",
        "uv pip install --system -e /workspace/sglang/python",
        "uv pip uninstall --system sgl-deep-gemm || true",
    )
    .run_commands(
        # Layer 2: Lattice@d7a8f4f + SparseGEMM@1bf226e (SM80 AEP) + sglang@e0d582d (fused preprocess + fast silu + optimal m_alignment)
        "echo 'rev=1bf226e_sglang_e0d582d'",
        "git -C /workspace/sglang fetch origin feat/dense-ampere-sparse-gemm --depth 1 && git -C /workspace/sglang reset --hard FETCH_HEAD",
        "git clone --depth 1 -b feat/dense-accuracy-eval https://github.com/bwf02/Lattice.git /workspace/Lattice",
        "git clone --depth 1 --recurse-submodules --shallow-submodules -b feat/unified-sglang-api https://github.com/bwf02/SparseGEMM.git /workspace/SparseGEMM",
        "cd /workspace/SparseGEMM && rm -rf build && CC=gcc CXX=g++ CUDA_HOME=/usr/local/cuda DG_FORCE_BUILD=1 pip install --no-build-isolation --no-deps --force-reinstall .",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "DG_JIT_CACHE_DIR": "/vol/deep_gemm_cache",
        "PYTHONPATH": "/workspace/Lattice",
    })
)


@app.function(
    image=cpu_image,
    cpu=8,
    memory=65536,
    timeout=3600,
    volumes={"/vol": vol},
)
def prepare_model_cpu(model_tag: str) -> str:
    """Download HF checkpoint and export 25% Tile-Aligned HiBNM on cheap CPU."""
    spec = MODEL_SPECS[model_tag]
    model_dir = Path(f"/vol/models/{model_tag}")
    exp_dir = Path(f"/vol/exports/{model_tag}")
    model_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    if not (model_dir / "config.json").is_file():
        print(f"[dl] Downloading {spec['repo_id']} -> {model_dir}...", flush=True)
        t0 = time.time()
        from huggingface_hub import snapshot_download
        snapshot_download(
            spec["repo_id"],
            local_dir=str(model_dir),
            ignore_patterns=["*.gguf", "*.bin", "original/*"],
        )
        print(f"[dl] Finished {model_tag} in {time.time() - t0:.1f}s", flush=True)
        vol.commit()
    else:
        print(f"[dl] Reusing cached {model_dir}", flush=True)

    if not (exp_dir / "manifest.json").is_file():
        print(f"[export] Exporting {model_tag} (align_block_h=256)...", flush=True)
        t0 = time.time()
        cmd = [
            "python", "/workspace/Lattice/scripts/export_qwen15_moe_sparse_gemm.py",
            "--model-dir", str(model_dir),
            "--output-dir", str(exp_dir),
            "--no-download",
            "--block-h", "64", "--block-w", "64", "--block-n", "1", "--block-m", "2",
            "--align-block-h", "256",
            "--score-mode", "max_row_squared",
            "--dtype", "bfloat16",
            "--skip-first-layers", "0", "--skip-last-layers", "0",
            "--num-workers", "8",
        ]
        if spec["include_shared_expert"]:
            cmd.append("--include-shared-expert")
        env = os.environ.copy()
        env["PYTHONPATH"] = "/workspace/Lattice"
        subprocess.run(cmd, cwd="/workspace", env=env, check=True)
        print(f"[export] Finished {model_tag} in {time.time() - t0:.1f}s", flush=True)
        vol.commit()
    else:
        print(f"[export] Reusing cached {exp_dir}/manifest.json", flush=True)

    return str(exp_dir / "manifest.json")


def _run_e2e_impl(model_tag: str, backends_to_run: list[str], force: bool = False) -> dict:
    import aiohttp

    spec = MODEL_SPECS[model_tag]
    model_dir = f"/vol/models/{model_tag}"
    exp_dir = f"/vol/exports/{model_tag}"
    out_dir = Path(f"/vol/results/a100_e2e/{model_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    Path("/vol/deep_gemm_cache").mkdir(parents=True, exist_ok=True)

    PORT = 30000
    BASE_URL = f"http://127.0.0.1:{PORT}"
    DECODE_CONCURRENCIES = [8, 16, 32, 64]
    PREFILL_NUM_PROMPTS = [4, 8, 16]

    def start_server(bname: str, extra_env: dict, log_path: Path):
        env = os.environ.copy()
        env["PYTHONPATH"] = "/workspace/Lattice"
        env["DG_JIT_CACHE_DIR"] = "/vol/deep_gemm_cache"
        for k in ("SGLANG_SPARSE_GEMM_PATH", "SGLANG_SPARSE_GEMM_MOE_PATH", "SGLANG_SLIDESPARSE_BASELINE"):
            env.pop(k, None)
        env.update(extra_env)

        cmd = [
            "python", "-m", "sglang.launch_server",
            "--model-path", model_dir,
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "--dtype", "bfloat16",
            "--tp-size", str(spec["tp_size"]),
            "--mem-fraction-static", str(spec["mem_frac"]),
            "--chunked-prefill-size", "16384",
            "--max-prefill-tokens", "16384",
            "--cuda-graph-max-bs", "64",
            "--cuda-graph-backend-prefill", "disabled",
            "--disable-radix-cache",
        ]
        if bname == "sparse_gemm" and spec["model_type"] == "moe":
            cmd += ["--moe-runner-backend", "sparse_gemm"]
        if model_tag == "llama4_scout":
            cmd += ["--context-length", "32768"]
        if spec["trust_remote_code"]:
            cmd += ["--trust-remote-code"]

        log_f = open(log_path, "w")
        proc = subprocess.Popen(cmd, cwd="/workspace", env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        for _ in range(360):
            if proc.poll() is not None:
                log_f.close()
                tail = log_path.read_text()[-2000:]
                raise RuntimeError(f"SGLang exited ({proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                    if r.status == 200:
                        print(f"[server] {model_tag}/{bname} ready in {time.time() - t0:.1f}s", flush=True)
                        return proc, log_f
            except Exception:
                pass
            time.sleep(2)
        raise TimeoutError(f"Server timed out; tail:\n{log_path.read_text()[-2000:]}")

    def stop_server(proc, log_f):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        for _ in range(20):
            if proc.poll() is not None:
                break
            time.sleep(0.5)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        try:
            log_f.close()
        except Exception:
            pass
        time.sleep(3)

    async def send_one_stream(session, input_ids: list[int], max_new_tokens: int):
        payload = {
            "input_ids": input_ids,
            "sampling_params": {"max_new_tokens": max_new_tokens, "ignore_eos": True, "temperature": 0.0},
            "stream": True,
        }
        t0 = time.perf_counter()
        ttft = None
        async with session.post(f"{BASE_URL}/generate", json=payload) as resp:
            async for raw_line in resp.content:
                if raw_line.startswith(b"data: ") and ttft is None:
                    ttft = time.perf_counter() - t0
        t1 = time.perf_counter()
        return ttft or (t1 - t0), t1 - t0

    async def run_batch_decode(c: int, out_len: int = 256):
        prompts = [[100 + ((i * 37 + j) % 900) for j in range(16)] for i in range(c)]
        timeout = aiohttp.ClientTimeout(total=600)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            t0 = time.perf_counter()
            res = await asyncio.gather(*[send_one_stream(session, p, out_len) for p in prompts])
            wall = time.perf_counter() - t0
        tpots = [((tot - ttft) * 1000.0 / max(out_len - 1, 1)) for ttft, tot in res]
        return statistics.median(tpots), (c * out_len) / wall

    async def run_batch_prefill(np_: int, prompt_len: int = 1024, round_idx: int = 0):
        prompts = [[100 + ((round_idx * 997 + i * 53 + j) % 900) for j in range(prompt_len)] for i in range(np_)]
        timeout = aiohttp.ClientTimeout(total=600)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            t0 = time.perf_counter()
            await asyncio.gather(*[send_one_stream(session, p, 1) for p in prompts])
            wall = time.perf_counter() - t0
        return wall, (np_ * prompt_len) / wall

    def compute_speedup(backends: dict) -> dict:
        base = backends["baseline"]
        sp = {}
        for bname, data in backends.items():
            if bname == "baseline":
                continue
            sp[bname] = {"decode": {}, "prefill": {}}
            for ck, bv in base["decode"].items():
                sp[bname]["decode"][ck] = round(bv["median_tpot_ms"] / data["decode"][ck]["median_tpot_ms"], 4)
            for mk, bv in base["prefill"].items():
                sp[bname]["prefill"][mk] = round(data["prefill"][mk]["prefill_throughput_tok_s"] / bv["prefill_throughput_tok_s"], 4)
        return sp

    backends = json.loads(out_path.read_text()).get("backends", {}) if out_path.is_file() else {}
    sp_env = {"SGLANG_SPARSE_GEMM_MOE_PATH": exp_dir}
    # For dense models (and TP1 MoE with large shared_expert), enable 2D sparse GEMM too;
    # for Llama 4 Scout TP4, shared_expert down_proj is tiny (5120x2048), so keep it on cuBLAS.
    if model_tag != "llama4_scout":
        sp_env["SGLANG_SPARSE_GEMM_PATH"] = exp_dir
    specs = {
        "baseline": {},
        "sparse_gemm": sp_env,
    }

    for bname in backends_to_run:
        if bname in backends and not force:
            print(f"[skip] {model_tag}/{bname} already in {out_path}", flush=True)
            continue
        proc, log_f = start_server(bname, specs[bname], out_dir / f"server_{bname}.log")
        res = {"decode": {}, "prefill": {}}
        try:
            print(f"  [{model_tag}/{bname}] Warmup...", flush=True)
            asyncio.run(run_batch_decode(8, out_len=16))
            asyncio.run(run_batch_prefill(4, prompt_len=1024))
            for c in DECODE_CONCURRENCIES:
                tpots, tps = [], []
                for _ in range(3):
                    tpot, tp = asyncio.run(run_batch_decode(c, out_len=256))
                    tpots.append(tpot)
                    tps.append(tp)
                res["decode"][f"c{c}"] = {
                    "median_tpot_ms": statistics.median(tpots),
                    "output_throughput_tok_s": statistics.median(tps),
                    "raw_tpots": tpots,
                    "raw_throughputs": tps,
                }
                print(f"  [{model_tag}/{bname}] decode c{c:2d}: median_tpot={statistics.median(tpots):.3f}ms, out_tp={statistics.median(tps):.1f} tok/s", flush=True)
            for np_ in PREFILL_NUM_PROMPTS:
                m = np_ * 1024
                lats, tps = [], []
                for r_i in range(3):
                    lat, tp = asyncio.run(run_batch_prefill(np_, prompt_len=1024, round_idx=r_i + 1))
                    lats.append(lat)
                    tps.append(tp)
                res["prefill"][f"m{m}"] = {
                    "prefill_latency_s": statistics.median(lats),
                    "prefill_throughput_tok_s": statistics.median(tps),
                    "raw_lats": lats,
                    "raw_tps": tps,
                }
                print(f"  [{model_tag}/{bname}] prefill m{m:5d}: median_lat={statistics.median(lats):.4f}s, tp={statistics.median(tps):.1f} tok/s", flush=True)
        finally:
            stop_server(proc, log_f)

        backends[bname] = res
        summary = {
            "model": model_tag,
            "model_type": spec["model_type"],
            "gpu": f"{spec['tp_size']}xA100-80GB",
            "tp_size": spec["tp_size"],
            "full_layer_pruning": True,
            "include_shared_expert": spec["include_shared_expert"],
            "align_block_h": 256,
            "backends": backends,
            "speedup": compute_speedup(backends) if "baseline" in backends else {},
        }
        out_path.write_text(json.dumps(summary, indent=2))
        vol.commit()
        print(f"[saved] {out_path} (backends={list(backends.keys())})", flush=True)

    return json.loads(out_path.read_text())


@app.function(
    image=gpu_image,
    gpu="A100-80GB",
    timeout=3600,
    volumes={"/vol": vol},
)
def bench_1x80gb(model_tag: str, backends: list[str] = ["baseline", "sparse_gemm"], force: bool = False) -> dict:
    return _run_e2e_impl(model_tag, backends, force=force)


@app.function(
    image=gpu_image,
    gpu="A100-80GB:4",
    timeout=3600,
    volumes={"/vol": vol},
)
def bench_4x80gb(model_tag: str, backends: list[str] = ["baseline", "sparse_gemm"], force: bool = False) -> dict:
    return _run_e2e_impl(model_tag, backends, force=force)


@app.local_entrypoint()
def main(action: str = "prepare", model: str = "qwen3_32b", backends: str = "baseline,sparse_gemm", force: bool = False):
    if action == "prepare":
        res = prepare_model_cpu.remote(model)
        print("Prepared:", res)
    elif action == "bench":
        b_list = [b.strip() for b in backends.split(",") if b.strip()]
        spec = MODEL_SPECS[model]
        if spec["gpu_tier"] == "1x80gb":
            summary = bench_1x80gb.remote(model, b_list, force=force)
        else:
            summary = bench_4x80gb.remote(model, b_list, force=force)
        out_local = Path(f"/Users/buwf/Code/papers/xidian-master-paper/code/Lattice/artifacts/results/a100_e2e/{model}/summary.json")
        out_local.parent.mkdir(parents=True, exist_ok=True)
        out_local.write_text(json.dumps(summary, indent=2))
        print(f"Saved local summary to {out_local}")
        print(json.dumps(summary.get("speedup", {}), indent=2))
    else:
        raise ValueError(f"Unknown action: {action}")
