#!/usr/bin/env bash
set -euo pipefail

# Two-stage accuracy evaluation driver:
#   Stage 1 (PyTorch / ACC_PYTHON): Prune model + save BF16 zero-masked checkpoint + compute WikiText-2 PPL
#   Stage 2 (Lattice SGLang / SGLANG_PYTHON + ACC_PYTHON): Launch sglang.launch_server & run lm-eval via --backend sglang
#
# Usage:
#   MODEL_DIR=/path/to/Qwen3-8B OUT_ROOT=results/qwen3-8b \
#   ACC_PYTHON=.venv-accuracy/bin/python SGLANG_PYTHON=.venv-sglang/bin/python \
#   bash evaluation/run_sglang_accuracy_suite.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_DIR="${MODEL_DIR:?MODEL_DIR must point to a local HF checkpoint directory}"
OUT_ROOT="${OUT_ROOT:?OUT_ROOT must be set to an output directory}"
ACC_PYTHON="${ACC_PYTHON:-python3}"
SGLANG_PYTHON="${SGLANG_PYTHON:-$ACC_PYTHON}"
RECIPES="${RECIPES:-dense hibnm25 unstructured25}"
TASKS="${TASKS:-gsm8k math500 mmlu}"
TARGET_SCOPE="${TARGET_SCOPE:-auto}"
SKIP_FIRST_LAYERS="${SKIP_FIRST_LAYERS:-0}"
SKIP_LAST_LAYERS="${SKIP_LAST_LAYERS:-0}"
NSAMPLES="${NSAMPLES:-32}"
CALIB_LEN="${CALIB_LEN:-2048}"
SEED="${SEED:-0}"
DTYPE="${DTYPE:-bfloat16}"
DEVICE_MAP="${DEVICE_MAP:-cuda:0}"
SERVER_HOST="${SERVER_HOST:-127.0.0.1}"
SERVER_PORT="${SERVER_PORT:-30000}"
SGLANG_CONCURRENCY="${SGLANG_CONCURRENCY:-16}"
MMLU_CONCURRENCY="${MMLU_CONCURRENCY:-4}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.72}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-1024}"
SERVER_STARTUP_TIMEOUT="${SERVER_STARTUP_TIMEOUT:-300}"
LIMIT="${LIMIT:-}"
EVAL_PPL="${EVAL_PPL:-1}"
KEEP_CHECKPOINTS="${KEEP_CHECKPOINTS:-0}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:-}"

mkdir -p "${OUT_ROOT}/pruning" "${OUT_ROOT}/accuracy" "${OUT_ROOT}/logs" "${OUT_ROOT}/checkpoints"

SERVER_PID=""
cleanup_server() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[sglang] Stopping server PID ${SERVER_PID}..."
    kill "${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    kill -9 "${SERVER_PID}" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap cleanup_server EXIT

wait_for_server() {
  local url="http://${SERVER_HOST}:${SERVER_PORT}/v1/models"
  local elapsed=0
  echo "[sglang] Waiting for ${url} (timeout=${SERVER_STARTUP_TIMEOUT}s)..."
  while (( elapsed < SERVER_STARTUP_TIMEOUT )); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "[sglang] ERROR: server process exited early!" >&2
      return 1
    fi
    if curl -fsS "${url}" >/dev/null 2>&1; then
      echo "[sglang] Server ready after ${elapsed}s."
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done
  echo "[sglang] ERROR: timed out waiting for server after ${SERVER_STARTUP_TIMEOUT}s." >&2
  return 1
}

RESULT_FILES=()

for recipe in ${RECIPES}; do
  echo "============================================================"
  echo "[suite] Running recipe: ${recipe}"
  echo "============================================================"

  STAGE1_JSON="${OUT_ROOT}/pruning/${recipe}.json"
  STAGE2_JSON="${OUT_ROOT}/accuracy/${recipe}.json"
  CKPT_DIR="${OUT_ROOT}/checkpoints/${recipe}"
  SERVER_LOG="${OUT_ROOT}/logs/sglang-${recipe}.log"

  PRUNE_ARGS=()
  SKIP_PRUNING_FLAG=()
  EVAL_MODEL="${CKPT_DIR}"

  case "${recipe}" in
    dense)
      PRUNE_ARGS=(--sparsity-type dense --sparsity-ratio 0.0)
      EVAL_MODEL="${MODEL_DIR}"
      ;;
    hibnm25)
      PRUNE_ARGS=(--sparsity-type hibnm --sparsity-ratio 0.25 --prune-method wanda
                  --hybrid-block-score max_row_squared --block-h 64 --block-w 64 --block-n 1 --block-m 2)
      SKIP_PRUNING_FLAG=(--skip-pruning)
      ;;
    nm24)
      PRUNE_ARGS=(--sparsity-type 2:4 --sparsity-ratio 0.50 --prune-method wanda)
      SKIP_PRUNING_FLAG=(--skip-pruning)
      ;;
    unstructured25)
      PRUNE_ARGS=(--sparsity-type unstructured --sparsity-ratio 0.25 --prune-method wanda)
      SKIP_PRUNING_FLAG=(--skip-pruning)
      ;;
    *)
      echo "[suite] ERROR: unknown recipe '${recipe}'" >&2
      exit 1
      ;;
  esac

  # Stage 1: Prune + Save (+ optional WikiText-2 PPL)
  if [[ "${recipe}" == "dense" && "${EVAL_PPL}" != "1" ]]; then
    echo "[stage1] Skipping Stage 1 for dense (EVAL_PPL=${EVAL_PPL})."
  elif [[ ! -f "${STAGE1_JSON}" ]]; then
    SAVE_ARGS=()
    if [[ "${recipe}" != "dense" ]]; then
      rm -rf "${CKPT_DIR}"
      SAVE_ARGS=(--save-model "${CKPT_DIR}")
    fi
    PPL_ARGS=()
    if [[ "${EVAL_PPL}" == "1" ]]; then
      PPL_ARGS=(--eval-ppl)
    fi
    echo "[stage1] Running pruning (EVAL_PPL=${EVAL_PPL}) for ${recipe}..."
    "${ACC_PYTHON}" "${REPO_ROOT}/evaluation/run_sparse_accuracy.py" \
      --model "${MODEL_DIR}" \
      --label "${recipe}" \
      --target-scope "${TARGET_SCOPE}" \
      --skip-first-layers "${SKIP_FIRST_LAYERS}" \
      --skip-last-layers "${SKIP_LAST_LAYERS}" \
      "${PRUNE_ARGS[@]}" \
      --nsamples "${NSAMPLES}" \
      --calibration-length "${CALIB_LEN}" \
      --seed "${SEED}" \
      --dtype "${DTYPE}" \
      --device-map "${DEVICE_MAP}" \
      --prune-only "${PPL_ARGS[@]}" \
      "${SAVE_ARGS[@]}" \
      --output "${STAGE1_JSON}"
  else
    echo "[stage1] Reusing existing ${STAGE1_JSON}"
  fi

  # Stage 2: SGLang-accelerated lm-eval (one JSON saved per task for crash-safe resume)
  if [[ ! -f "${STAGE2_JSON}" ]]; then
    MISSING_TASKS=()
    for task in ${TASKS}; do
      if [[ ! -f "${OUT_ROOT}/accuracy/${recipe}_${task}.json" ]]; then
        MISSING_TASKS+=("${task}")
      fi
    done

    if (( ${#MISSING_TASKS[@]} > 0 )); then
      cleanup_server
      echo "[stage2] Launching Lattice SGLang server for ${recipe} (${EVAL_MODEL})..."
      # shellcheck disable=SC2086
      PATH="$(dirname "${SGLANG_PYTHON}"):${PATH}" "${SGLANG_PYTHON}" -m sglang.launch_server \
        --model-path "${EVAL_MODEL}" \
        --served-model-name "${recipe}" \
        --host "${SERVER_HOST}" \
        --port "${SERVER_PORT}" \
        --dtype "${DTYPE}" \
        --mem-fraction-static "${MEM_FRACTION_STATIC}" \
        --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}" \
        --max-prefill-tokens "${CHUNKED_PREFILL_SIZE}" \
        ${EXTRA_SGLANG_ARGS} \
        >"${SERVER_LOG}" 2>&1 &
      SERVER_PID=$!

      wait_for_server

      LIMIT_ARGS=()
      if [[ -n "${LIMIT}" ]]; then
        LIMIT_ARGS=(--limit "${LIMIT}")
      fi

      PPL_JSON_ARGS=()
      if [[ -f "${STAGE1_JSON}" ]]; then
        PPL_JSON_ARGS=(--ppl-json "${STAGE1_JSON}")
      fi

      for task in "${MISSING_TASKS[@]}"; do
        TASK_JSON="${OUT_ROOT}/accuracy/${recipe}_${task}.json"
        TASK_CONC="${SGLANG_CONCURRENCY}"
        if [[ "${task}" == "mmlu" ]]; then
          TASK_CONC="${MMLU_CONCURRENCY}"
        fi
        echo "[stage2] Running lm-eval (${task}, concurrency=${TASK_CONC}) via SGLang for ${recipe}..."
        "${ACC_PYTHON}" "${REPO_ROOT}/evaluation/run_sparse_accuracy.py" \
          --model "${EVAL_MODEL}" \
          --label "${recipe}_${task}" \
          --target-scope "${TARGET_SCOPE}" \
          "${SKIP_PRUNING_FLAG[@]}" \
          --backend sglang \
          --sglang-url "http://${SERVER_HOST}:${SERVER_PORT}" \
          --sglang-model "${recipe}" \
          --sglang-concurrency "${TASK_CONC}" \
          --tasks "${task}" \
          --seed "${SEED}" \
          --dtype "${DTYPE}" \
          "${PPL_JSON_ARGS[@]}" \
          "${LIMIT_ARGS[@]}" \
          --output "${TASK_JSON}"
      done

      cleanup_server
    fi

    # Merge per-task JSONs into unified schema-v2 recipe JSON
    "${ACC_PYTHON}" - "${OUT_ROOT}/accuracy" "${recipe}" "${STAGE2_JSON}" ${TASKS} <<'PY'
import json, sys
from pathlib import Path
from evaluation.accuracy_io import scores_from_tasks, write_json

acc_dir, recipe, out_path, *tasks = sys.argv[1:]
merged_tasks, base = {}, None
for task in tasks:
    d = json.loads((Path(acc_dir) / f"{recipe}_{task}.json").read_text())
    if base is None:
        base = dict(d)
    merged_tasks.update(d["tasks"])
base["label"] = recipe
base["protocol"] = dict(base["protocol"], tasks=sorted(set(tasks)))
base["tasks"] = merged_tasks
base["scores"] = scores_from_tasks(merged_tasks)
write_json(out_path, base)
print(f"[stage2] Merged {len(tasks)} task(s) into {out_path}:", json.dumps(base["scores"]))
PY
  else
    echo "[stage2] Reusing existing ${STAGE2_JSON}"
  fi

  if [[ "${KEEP_CHECKPOINTS}" == "0" && "${recipe}" != "dense" && -d "${CKPT_DIR}" ]]; then
    echo "[suite] Cleaning up temporary checkpoint ${CKPT_DIR} to save disk space..."
    rm -rf "${CKPT_DIR}"
  fi

  RESULT_FILES+=("${STAGE2_JSON}")
done

echo "============================================================"
echo "[suite] Summarizing results..."
echo "============================================================"
"${ACC_PYTHON}" "${REPO_ROOT}/evaluation/summarize_accuracy.py" \
  "${RESULT_FILES[@]}" \
  --dense-label dense \
  --output "${OUT_ROOT}/summary.csv" || true
cat "${OUT_ROOT}/summary.csv" 2>/dev/null || true
