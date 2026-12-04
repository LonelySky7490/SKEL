#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"
PYTHON_BIN="${SKEL_BOOTSTRAP_PYTHON:-python3}"
"$PYTHON_BIN" -c 'import sys; assert (3,10) <= sys.version_info < (3,13), "Use Python 3.10, 3.11 or 3.12"'
"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
.venv/bin/python -m pip install -r requirements-experiments.txt
.venv/bin/python -c 'import torch; print("torch:",torch.__version__,"CUDA:",torch.version.cuda,"available:",torch.cuda.is_available()); assert torch.cuda.is_available(), "CUDA driver/GPU not available"'
.venv/bin/python -m pytest -q tests
