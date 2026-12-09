#!/usr/bin/env bash
# Set up LLMtrain with uv on a machine without conda (RUNBOOK step 1, "用 uv 安裝").
#   bash scripts/setup_uv.sh [auto|cu128|cu126|cu124]
# Creates .venv (Python 3.11) in the repo, installs the CUDA build of torch that matches the
# driver, then this project and its tests. auto lets uv pick the build from the driver version.
# Afterwards: source .venv/bin/activate, and run python directly (not uv run / uv sync, which
# would resolve torch from PyPI again).
set -euo pipefail

backend="${1:-auto}"
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then
    echo "uv not found; install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi
uv --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "warning: nvidia-smi failed" >&2

uv venv --python 3.11 .venv  # uv puts a .gitignore inside, so git ignores the whole folder
uv pip install --python .venv/bin/python --torch-backend "$backend" torch torchvision torchaudio
# Same --torch-backend, so resolving the project's requirements cannot swap torch for another build.
uv pip install --python .venv/bin/python --torch-backend "$backend" -e ".[test]"

.venv/bin/python - <<'EOF'
import torch
print("torch", torch.__version__, "CUDA", torch.version.cuda, "available:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GB, bf16: {torch.cuda.is_bf16_supported()}")
if not torch.cuda.is_available():
    raise SystemExit("torch cannot see the GPU: try another backend, e.g. bash scripts/setup_uv.sh cu126")
# transformers 5.x refuses torch.load below torch 2.6 (CVE-2025-32434), and --resume loads the
# optimizer and RNG state with torch.load. With a CUDA 12.2 driver `auto` may pick cu121 (torch 2.5.1).
major, minor = (int(x) for x in torch.__version__.split(".")[:2])
if (major, minor) < (2, 6):
    raise SystemExit(f"torch {torch.__version__} is older than 2.6: rm -rf .venv && bash scripts/setup_uv.sh cu124")
EOF
.venv/bin/python -m pytest -q
echo "done: source .venv/bin/activate"
