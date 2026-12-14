#!/usr/bin/env bash
set -euo pipefail

# One-click bootstrap for LATTICE accuracy evaluation (PyTorch pruning + Lattice SGLang accelerated lm-eval).
# Tested on Google Colab L4/A100/H100 (CUDA 13.0, Ubuntu 22.04/24.04).
#
# Lessons / pitfalls baked into this script:
#   1. Lattice's pinned bwf02/sglang (33dc0d71) builds a PyO3 Rust extension (sglang-grpc)
#      -> install minimal rustup toolchain automatically if cargo is absent.
#   2. Keep .venv-accuracy and .venv-sglang separate because sglang pins torch 2.11+cu130 &
#      transformers 5.12 while lm-eval 0.4.11 accuracy runner pins transformers 5.17 & antlr4==4.11.1.
#   3. minerva_math500 strictly asserts antlr4-python3-runtime==4.11.* (pinned in requirements-accuracy.txt).
#   4. FlashInfer JIT inside SGLang requires `ninja` on PATH (handled by run_sglang_accuracy_suite.sh).
#   5. huggingface_hub>=1.33 requires namespaced dataset ID `Salesforce/wikitext` (fixed in data.py & run_sparse_accuracy.py).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(dirname "${REPO_ROOT}")}"
SGLANG_DIR="${SGLANG_DIR:-${WORKSPACE_ROOT}/sglang}"
SGLANG_REPO="${SGLANG_REPO:-https://github.com/bwf02/sglang.git}"
SGLANG_COMMIT="${SGLANG_COMMIT:-33dc0d715d28fd1757649e3e95b5180c92291c08}"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
ACC_VENV="${ACC_VENV:-${REPO_ROOT}/.venv-accuracy}"
SGLANG_VENV="${SGLANG_VENV:-${REPO_ROOT}/.venv-sglang}"

echo "=== [1/4] Checking uv & Rust toolchain ==="
if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="${HOME}/.cargo/bin:${PATH}"
rustc --version

echo "=== [2/4] Preparing Lattice SGLang fork (${SGLANG_COMMIT}) ==="
if [[ ! -d "${SGLANG_DIR}/.git" ]]; then
  git clone --branch main "${SGLANG_REPO}" "${SGLANG_DIR}"
fi
git -C "${SGLANG_DIR}" checkout "${SGLANG_COMMIT}"

echo "=== [3/4] Creating accuracy venv (${ACC_VENV}) ==="
if [[ ! -d "${ACC_VENV}" ]]; then
  uv venv --python "${PYTHON_BIN}" "${ACC_VENV}"
fi
uv pip install --python "${ACC_VENV}/bin/python" torch --index-url "${TORCH_INDEX_URL}"
uv pip install --python "${ACC_VENV}/bin/python" -r "${REPO_ROOT}/requirements.txt"

echo "=== [4/4] Creating SGLang venv (${SGLANG_VENV}) ==="
if [[ ! -d "${SGLANG_VENV}" ]]; then
  uv venv --python "${PYTHON_BIN}" "${SGLANG_VENV}"
fi
uv pip install --python "${SGLANG_VENV}/bin/python" --upgrade pip setuptools wheel packaging ninja
uv pip install --python "${SGLANG_VENV}/bin/python" -e "${SGLANG_DIR}/python"

echo "=== Verification ==="
PYTHONPATH="${REPO_ROOT}" "${ACC_VENV}/bin/python" -m pytest "${REPO_ROOT}/evaluation/tests" -q
"${SGLANG_VENV}/bin/python" -c "import torch, sglang; print('SGLang:', sglang.__file__, 'torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', torch.cuda.is_available())"
echo "Bootstrap complete! Run evaluation via:"
echo "  MODEL_DIR=/path/to/model OUT_ROOT=results/run ACC_PYTHON=${ACC_VENV}/bin/python SGLANG_PYTHON=${SGLANG_VENV}/bin/python bash ${REPO_ROOT}/evaluation/run_sglang_accuracy_suite.sh"
