#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "=== 1. Checking GPU ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "[WARN] nvidia-smi not found; training will fall back to CPU."
fi

echo "=== 2. Creating Python virtual environment (.venv_remote) ==="
PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ ! -d ".venv_remote" ]; then
  "$PYTHON_BIN" -m venv .venv_remote
fi
source .venv_remote/bin/activate
python -m pip install --upgrade pip

echo "=== 3. Installing PyTorch + Training Dependencies ==="
if ! python -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  echo "[INFO] Installing PyTorch with CUDA 12.4 wheels..."
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
fi
pip install -r requirements_remote.txt

echo "=== 4. Verifying environment ==="
python -c "
import torch, transformers, datasets, peft, accelerate
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
print('Transformers:', transformers.__version__, '| Datasets:', datasets.__version__)
"
echo "[OK] Remote Linux environment is ready. Run ./run_remote_train.sh all"
