"""Lightweight CPU-only Modal app to download & export the 3 A100-80GB models to Volume."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("lattice-a100-80gb-prepare")
vol = modal.Volume.from_name("lattice-a100-80g-vol", create_if_missing=True)

MODEL_SPECS = {
    "qwen3_32b": {
        "repo_id": "Qwen/Qwen3-32B",
        "include_shared_expert": False,
    },
    "qwen3_30b_a3b": {
        "repo_id": "Qwen/Qwen3-30B-A3B",
        "include_shared_expert": False,
    },
    "llama4_scout": {
        "repo_id": "unsloth/Llama-4-Scout-17B-16E-Instruct",
        "include_shared_expert": True,
    },
}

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


@app.function(
    image=cpu_image,
    cpu=8,
    memory=131072,
    timeout=7200,
    volumes={"/vol": vol},
)
def prepare_model_cpu(model_tag: str) -> str:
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
        num_workers = "2" if model_tag == "llama4_scout" else "8"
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
            "--num-workers", num_workers,
        ]
        if spec["include_shared_expert"]:
            cmd.append("--include-shared-expert")
        env = os.environ.copy()
        env["PYTHONPATH"] = "/workspace/Lattice:/workspace/SparseGEMM"
        subprocess.run(cmd, cwd="/workspace", env=env, check=True)
        print(f"[export] Finished {model_tag} in {time.time() - t0:.1f}s", flush=True)
        vol.commit()
    else:
        print(f"[export] Reusing cached {exp_dir}/manifest.json", flush=True)

    return str(exp_dir / "manifest.json")


@app.local_entrypoint()
def main(models: str = "qwen3_32b,qwen3_30b_a3b,llama4_scout"):
    tags = [m.strip() for m in models.split(",") if m.strip()]
    results = list(prepare_model_cpu.map(tags))
    for tag, res in zip(tags, results):
        print(f"[DONE] {tag} -> {res}")
