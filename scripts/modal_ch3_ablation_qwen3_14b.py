"""Isolated Modal A100-40GB App for Chapter 3 Qwen3-14B 3x2 Pruning Ablation.

Uses dedicated App ('lattice-ch3-ablation-14b') and Volume ('lattice-ch3-ablation-vol')
so it never interferes with any other Modal jobs or Volumes in the workspace.

Usage (via /Users/buwf/.local/bin/modal):
  # Step 1: Cheap CPU download of Qwen3-14B + WikiText-2 to isolated Volume (0 GPU cost)
  modal run modal_ch3_ablation_qwen3_14b.py --action prepare
  # Step 2: Run full 3x2 ablation on 1x A100-40GB ($2.19/hr, ~1.5h)
  modal run modal_ch3_ablation_qwen3_14b.py --action run
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "lattice-ch3-ablation-14b"
VOL_NAME = "lattice-ch3-ablation-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

# Step 1: Lightweight CPU image for downloading Qwen3-14B + datasets to /vol (0 GPU cost)
cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.26.0", "hf_transfer", "datasets")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/vol/hf_cache"})
)

# Step 2: CUDA 13.0 GPU image with SGLang + lm-eval==0.4.11 + math-verify + Lattice@1634540
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential", "cmake", "ninja-build", "curl", "libnuma-dev")
    .pip_install("uv", "packaging", "wheel", "setuptools", "ninja", "hf_transfer")
    .run_commands(
        # Layer 1: SGLang + CUDA 13 dependencies (cached)
        "git clone --depth 1 -b feat/dense-ampere-sparse-gemm https://github.com/bwf02/sglang.git /workspace/sglang",
        "sed -i '/setuptools-rust.ext-modules/,+3d' /workspace/sglang/python/pyproject.toml",
        "uv pip install --system -e /workspace/sglang/python",
        # Install lm-eval 0.4.11 + math_verify for GSM8K & Minerva MATH-500
        "uv pip install --system 'lm-eval==0.4.11' 'math-verify' 'sympy' 'antlr4-python3-runtime==4.11' 'accelerate'",
    )
    .run_commands(
        # Layer 2: Lattice@6cfe0fe + lm-eval[api] extras (tenacity, etc.)
        "echo 'lattice_rev=6cfe0fe'",
        "git clone --depth 1 -b feat/dense-accuracy-eval https://github.com/bwf02/Lattice.git /workspace/Lattice",
        "uv pip install --system 'lm-eval[api]==0.4.11'",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": "/vol/hf_cache",
        "PYTHONPATH": "/workspace/Lattice",
    })
)

GROUPS = [
    ("mag_sos", "magnitude", "squared_sum", True),
    ("mag_mrss", "magnitude", "max_row_squared", True),
    ("wanda_sos", "wanda", "squared_sum", True),
    ("wanda_mrss", "wanda", "max_row_squared", False),
    ("sparsegpt_sos", "sparsegpt", "squared_sum", True),
    ("sparsegpt_mrss", "sparsegpt", "max_row_squared", True),
]


@app.function(
    image=cpu_image,
    cpu=8,
    memory=32768,
    timeout=1800,
    volumes={"/vol": vol},
)
def prepare_cpu() -> str:
    from huggingface_hub import snapshot_download
    from datasets import load_dataset

    model_dir = Path("/vol/models/Qwen3-14B")
    model_dir.mkdir(parents=True, exist_ok=True)
    if not (model_dir / "config.json").is_file():
        print("[cpu] Downloading Qwen/Qwen3-14B -> /vol/models/Qwen3-14B...", flush=True)
        t0 = time.time()
        snapshot_download(
            "Qwen/Qwen3-14B",
            local_dir=str(model_dir),
            ignore_patterns=["*.gguf", "*.bin", "original/*"],
        )
        print(f"[cpu] Downloaded Qwen3-14B in {time.time() - t0:.1f}s", flush=True)
    else:
        print("[cpu] Reusing cached /vol/models/Qwen3-14B", flush=True)

    # Pre-cache WikiText-2 train/test in /vol/hf_cache
    print("[cpu] Pre-caching WikiText-2...", flush=True)
    load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    vol.commit()
    return str(model_dir)


@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    memory=65536,
    timeout=10800,
    volumes={"/vol": vol},
)
def run_ablation_a100(only_groups: list[str] | None = None, run_all_eval: bool = False) -> dict:
    lattice_dir = Path("/workspace/Lattice")
    model_dir = Path("/vol/models/Qwen3-14B")
    out_dir = Path("/vol/results/ch3_ablation_qwen3_14b")
    kl_ref_dir = Path("/tmp/kl_ref")
    ckpt_tmp = Path("/tmp/pruned_ckpt_tmp")
    out_dir.mkdir(parents=True, exist_ok=True)
    port = 30000

    env = os.environ.copy()
    env["PYTHONPATH"] = str(lattice_dir)
    env["HF_HOME"] = "/vol/hf_cache"

    def run_cmd(cmd: list[str]) -> None:
        print(f"[cmd] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(lattice_dir), env=env, check=True)

    def start_sglang(model_path: Path, log_path: Path):
        cmd = [
            "python", "-m", "sglang.launch_server",
            "--model-path", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--dtype", "bfloat16",
            "--mem-fraction-static", "0.85",
            "--cuda-graph-max-bs", "32",
        ]
        log_f = open(log_path, "w")
        proc = subprocess.Popen(cmd, cwd="/workspace", env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        for _ in range(240):
            if proc.poll() is not None:
                log_f.close()
                raise RuntimeError(f"SGLang exited ({proc.returncode}):\n{log_path.read_text()[-1500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        print(f"[sglang] Ready in {time.time() - t0:.1f}s ({model_path.name})", flush=True)
                        return proc, log_f
            except Exception:
                pass
            time.sleep(2)
        raise TimeoutError(f"SGLang timed out:\n{log_path.read_text()[-1500:]}")

    def stop_sglang(proc, log_f) -> None:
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

    # Stage 0: Dense (0%) WikiText-2 PPL + save exact KL reference (8 windows = 16,384 tokens)
    dense_p1 = out_dir / "dense_stage1.json"
    print("\n=== [Stage 0] Dense (0%) WikiText-2 PPL + Save KL Reference ===", flush=True)
    run_cmd([
        "python", "evaluation/run_sparse_accuracy.py",
        "--model", str(model_dir),
        "--output", str(dense_p1),
        "--label", "dense_ref",
        "--sparsity-type", "dense",
        "--prune-only",
        "--eval-ppl",
        "--save-kl-ref", str(kl_ref_dir),
        "--kl-windows", "8",
        "--seed", "0",
        "--dtype", "bfloat16",
        "--device-map", "cuda:0",
    ])
    vol.commit()

    summary: dict[str, dict] = {"dense_ref": json.loads(dense_p1.read_text())}

    for tag, method, score, need_eval in GROUPS:
        if only_groups and tag not in only_groups:
            continue
        s1_json = out_dir / f"{tag}_stage1.json"
        eval_json = out_dir / f"{tag}_eval.json"
        do_eval = need_eval or run_all_eval

        if s1_json.is_file() and (not do_eval or eval_json.is_file()):
            print(f"[skip] {tag} already in /vol", flush=True)
            summary[tag] = {
                "stage1": json.loads(s1_json.read_text()),
                "eval": json.loads(eval_json.read_text()) if eval_json.is_file() else None,
            }
            continue

        print(f"\n==================== [{tag}] method={method}, score={score} ====================", flush=True)
        if ckpt_tmp.exists():
            shutil.rmtree(ckpt_tmp)
        ckpt_tmp.mkdir(parents=True, exist_ok=True)

        # Stage 1: Prune + save temp checkpoint + PPL + exact KL
        run_cmd([
            "python", "evaluation/run_sparse_accuracy.py",
            "--model", str(model_dir),
            "--output", str(s1_json),
            "--label", tag,
            "--sparsity-type", "hibnm",
            "--sparsity-ratio", "0.25",
            "--prune-method", method,
            "--target-scope", "dense_mlp",
            "--skip-last-layers", "2",
            "--block-h", "64", "--block-w", "64", "--block-n", "1", "--block-m", "2",
            "--hybrid-block-score", score,
            "--nsamples", "32",
            "--calibration-length", "2048",
            "--seed", "0",
            "--dtype", "bfloat16",
            "--device-map", "cuda:0",
            "--save-model", str(ckpt_tmp),
            "--prune-only",
            "--eval-ppl",
            "--kl-ref-dir", str(kl_ref_dir),
            "--kl-windows", "8",
        ])
        s1_data = json.loads(s1_json.read_text())
        print(
            f"[stage1 {tag}] pruning_wall_s={s1_data.get('pruning_wall_s')}s | "
            f"PPL={s1_data['ppl']['value']:.4f} | KL={s1_data['ppl'].get('kl_div', -1):.6f}",
            flush=True,
        )
        vol.commit()

        # Stage 2: GSM8K + MATH-500 via SGLang
        ev_data = None
        if do_eval:
            proc, log_f = start_sglang(ckpt_tmp, out_dir / f"sglang_{tag}.log")
            try:
                run_cmd([
                    "python", "evaluation/run_sparse_accuracy.py",
                    "--model", str(ckpt_tmp),
                    "--output", str(eval_json),
                    "--label", tag,
                    "--skip-pruning",
                    "--backend", "sglang",
                    "--sglang-url", f"http://127.0.0.1:{port}",
                    "--sglang-concurrency", "32",
                    "--tasks", "gsm8k", "math500",
                    "--ppl-json", str(s1_json),
                    "--seed", "0",
                ])
            finally:
                stop_sglang(proc, log_f)
            ev_data = json.loads(eval_json.read_text())
            print(f"[eval {tag}] scores={ev_data['scores']}", flush=True)
            vol.commit()

        if ckpt_tmp.exists():
            shutil.rmtree(ckpt_tmp)

        summary[tag] = {"stage1": s1_data, "eval": ev_data}

    (out_dir / "summary_all.json").write_text(json.dumps(summary, indent=2))
    vol.commit()
    return summary


@app.local_entrypoint()
def main(action: str = "prepare", groups: str = "", run_all_eval: bool = False):
    if action == "prepare":
        res = prepare_cpu.remote()
        print("Prepared:", res)
    elif action == "run":
        g_list = [g.strip() for g in groups.split(",") if g.strip()] or None
        summary = run_ablation_a100.remote(g_list, run_all_eval)
        local_dir = Path("/Users/buwf/Code/papers/xidian-master-paper/code/Lattice/artifacts/results/dense_accuracy/qwen3-14b-ch3-ablation")
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "summary_all.json").write_text(json.dumps(summary, indent=2))
        print(f"Saved local summary to {local_dir / 'summary_all.json'}")
        for tag, payload in summary.items():
            if tag == "dense_ref":
                print(f"  {tag:16s} | PPL={payload['ppl']['value']:.4f} | KL=0.000000")
                continue
            s1 = payload["stage1"]
            ev = payload.get("eval")
            sc = ev["scores"] if ev else {}
            print(
                f"  {tag:16s} | prune={s1.get('pruning_wall_s')}s | "
                f"PPL={s1['ppl']['value']:.4f} | KL={s1['ppl'].get('kl_div', -1):.6f} | "
                f"scores={sc}"
            )
    else:
        raise ValueError(f"Unknown action: {action}")
