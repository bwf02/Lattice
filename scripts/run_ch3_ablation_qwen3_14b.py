#!/usr/bin/env python3
"""Automated 3x2 Pruning Algorithm Ablation Runner on Qwen3-14B (25% HiBNM).

Matrix (6 groups):
  Importance : Magnitude (0th-order) | Wanda (diag 2nd-order) | SparseGPT (full H^-1 + error comp)
  Block Loss : SoS (squared_sum)     | MRSS (max_row_squared)

Metrics per group:
  - GSM8K (1,319, 5-shot)
  - MATH-500 (500, 4-shot Minerva)
  - WikiText-2 PPL (full test split, 2048-token windows)
  - Exact full-vocab KL(p_dense || p_pruned) on 8 WikiText-2 test windows (16,384 tokens)
  - Offline pruning wall-clock time (pruning_wall_s)

Consistent with Table 3.2 (Qwen3-14B):
  - target_scope=dense_mlp, skip_last_layers=2 (114 FFN projections), 25% HiBNM (64x64, 1:2)
  - Calibration: WikiText-2 train, 32 samples x 2048 tokens, seed=0
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LATTICE_DIR = Path("/content/Lattice")
HF_PY = "/content/Lattice/.venv-hf/bin/python"
SGLANG_PY = "/content/Lattice/.venv-sglang/bin/python"
MODEL_DIR = Path("/content/models/Qwen3-14B")
WORK_DIR = Path("/content/ch3_ablation_qwen3_14b")
KL_REF_DIR = WORK_DIR / "kl_ref"
OUT_DIR = WORK_DIR / "results"
CKPT_TMP = WORK_DIR / "pruned_ckpt_tmp"
PORT = 30000

# (tag, method, score, need_lm_eval)
# Note: wanda_mrss already has full GSM8K (87.41%) & MATH-500 (53.40%) from Table 3.2;
# we still run Stage-1 pruning+PPL+KL (and optionally re-run GSM8K/MATH-500 if RUN_ALL=1).
GROUPS = [
    ("mag_sos", "magnitude", "squared_sum", True),
    ("mag_mrss", "magnitude", "max_row_squared", True),
    ("wanda_sos", "wanda", "squared_sum", True),
    ("wanda_mrss", "wanda", "max_row_squared", False),
    ("sparsegpt_sos", "sparsegpt", "squared_sum", True),
    ("sparsegpt_mrss", "sparsegpt", "max_row_squared", True),
]


def run_cmd(cmd: list[str], env: dict | None = None) -> None:
    print(f"[cmd] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(LATTICE_DIR), env=env, check=True)


def start_sglang(model_path: Path, log_path: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(LATTICE_DIR)
    cmd = [
        SGLANG_PY, "-m", "sglang.launch_server",
        "--model-path", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--dtype", "bfloat16",
        "--mem-fraction-static", "0.82",
        "--cuda-graph-max-bs", "64",
    ]
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd="/content", env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    for _ in range(240):
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"SGLang exited ({proc.returncode}):\n{log_path.read_text()[-1500:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    print(f"[sglang] Ready in {time.time() - t0:.1f}s ({model_path.name})", flush=True)
                    return proc, log_f
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"SGLang timed out; tail:\n{log_path.read_text()[-1500:]}")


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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env_hf = os.environ.copy()
    env_hf["PYTHONPATH"] = str(LATTICE_DIR)

    # Step 0: Dense reference PPL + save exact KL reference log-probs (8 windows = 16,384 tokens)
    dense_p1 = OUT_DIR / "dense_stage1.json"
    if not (KL_REF_DIR / "win_0.pt").is_file() or not dense_p1.is_file():
        print("\n=== [Stage 0] Dense (0%) WikiText-2 PPL + Save KL Reference ===", flush=True)
        run_cmd([
            HF_PY, "evaluation/run_sparse_accuracy.py",
            "--model", str(MODEL_DIR),
            "--output", str(dense_p1),
            "--label", "dense_ref",
            "--sparsity-type", "dense",
            "--prune-only",
            "--eval-ppl",
            "--save-kl-ref", str(KL_REF_DIR),
            "--kl-windows", "8",
            "--seed", "0",
            "--dtype", "bfloat16",
            "--device-map", "cuda:0",
        ], env=env_hf)
    else:
        print(f"[skip] Reusing existing Dense KL reference at {KL_REF_DIR}", flush=True)

    run_all_eval = os.environ.get("RUN_ALL_EVAL", "0") == "1"

    for tag, method, score, need_eval in GROUPS:
        s1_json = OUT_DIR / f"{tag}_stage1.json"
        eval_json = OUT_DIR / f"{tag}_eval.json"
        do_eval = need_eval or run_all_eval

        if s1_json.is_file() and (not do_eval or eval_json.is_file()):
            print(f"[skip] {tag} already completed", flush=True)
            continue

        print(f"\n==================== [{tag}] method={method}, score={score} ====================", flush=True)
        if CKPT_TMP.exists():
            shutil.rmtree(CKPT_TMP)
        CKPT_TMP.mkdir(parents=True, exist_ok=True)

        # Stage 1: Prune + save checkpoint (only if do_eval) + evaluate WikiText-2 PPL & exact KL
        cmd_s1 = [
            HF_PY, "evaluation/run_sparse_accuracy.py",
            "--model", str(MODEL_DIR),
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
            "--save-model", str(CKPT_TMP),
            "--prune-only",
            "--eval-ppl",
            "--kl-ref-dir", str(KL_REF_DIR),
            "--kl-windows", "8",
        ]
        run_cmd(cmd_s1, env=env_hf)
        s1_data = json.loads(s1_json.read_text())
        print(
            f"[stage1 {tag}] pruning_wall_s={s1_data.get('pruning_wall_s')}s | "
            f"PPL={s1_data['ppl']['value']:.4f} | KL={s1_data['ppl'].get('kl_div', -1):.6f}",
            flush=True,
        )

        # Stage 2: GSM8K + MATH-500 via SGLang server
        if do_eval:
            proc, log_f = start_sglang(CKPT_TMP, OUT_DIR / f"sglang_{tag}.log")
            try:
                run_cmd([
                    HF_PY, "evaluation/run_sparse_accuracy.py",
                    "--model", str(CKPT_TMP),
                    "--output", str(eval_json),
                    "--label", tag,
                    "--skip-pruning",
                    "--backend", "sglang",
                    "--sglang-url", f"http://127.0.0.1:{PORT}",
                    "--sglang-concurrency", "32",
                    "--tasks", "gsm8k", "math500",
                    "--ppl-json", str(s1_json),
                    "--seed", "0",
                ], env=env_hf)
            finally:
                stop_sglang(proc, log_f)
            ev = json.loads(eval_json.read_text())
            print(f"[eval {tag}] scores={ev['scores']}", flush=True)

        # Free temporary 28 GB checkpoint before next group
        if CKPT_TMP.exists():
            shutil.rmtree(CKPT_TMP)

    print("\n=== ALL_CH3_ABLATION_GROUPS_COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
