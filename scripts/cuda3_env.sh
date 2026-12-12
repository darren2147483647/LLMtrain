# Environment for a GPU run on a lab workstation without a scheduler (cuda3).
# Source it from the repo root with the free GPUs from nvidia-smi; do not execute it:
#
#   GPUS=0,1 . scripts/cuda3_env.sh
#
# POSIX sh (the login shell there is sh, which has `.` but no `source`). Nothing assigns GPUs
# on these machines: whatever is visible gets used, so GPUS is required, never defaulted.

if [ -z "${GPUS:-}" ]; then
    echo "usage: GPUS=<free GPUs from nvidia-smi, e.g. 0,1> . scripts/cuda3_env.sh" >&2
    return 1 2>/dev/null || exit 1
fi
if [ ! -f .venv/bin/activate ]; then
    echo "run from the repo root (no .venv/bin/activate here: $PWD)" >&2
    return 1 2>/dev/null || exit 1
fi

. .venv/bin/activate
# GPU numbers as in nvidia-smi (torch's default order puts the fastest card first).
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPUS"
# accelerate refuses to start on a machine with an RTX 40 card unless P2P/IB are off.
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
# hf-xet leaves unreadable symlinks in the cache on this NFS home.
export HF_HUB_DISABLE_XET=1
# The default matplotlib cache folder is not writable.
export MPLCONFIGDIR="$PWD/.mplcache"
# Lets PyTorch reuse fragmented free memory; 31B QLoRA runs within a few MB of the limit.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader -i "$GPUS"
