#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
import torch

print(f"PyTorch {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit(
        "No NVIDIA GPU is visible in the container. Enable Docker Desktop's WSL 2 GPU support "
        "and install a current NVIDIA Windows driver, then try again."
    )
print(f"GPU: {torch.cuda.get_device_name(0)}")
PY

echo "Running project tests..."
python -m unittest discover -s tests -t . -v

echo "Running the full experiment..."
exec bash scripts/run_all.sh
