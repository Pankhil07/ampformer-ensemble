#!/bin/bash
# Compare this package against the research pipeline's control-set predictions.
# Submit with: sbatch slurm/control_check.sh
# Every sequence instead of a sample:  CONTROL_ARGS=--all sbatch slurm/control_check.sh
#SBATCH -J ampformer_ensemble_control
# Any GPU except Blackwell: torch is pinned to a cu118 build, whose newest
# kernels are Hopper (sm_90), so the b300 nodes fail every CUDA call with
# "no kernel image is available". Everything older -- h100, a100, the
# gpusrv pool -- works, and excluding just the six Blackwell nodes queues
# far faster than pinning one GPU model.
#SBATCH -p gpu_p
#SBATCH --qos gpu_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=supergpu[36-41]
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

ROOT="${ROOT:-/lustre/groups/aih/gawade.pankhil/ampformer-ensemble}"
CONTROLS="${CONTROLS:-/lustre/groups/aih/gawade.pankhil/ampformer/control_sel_predictions}"
CONTROL_ARGS="${CONTROL_ARGS:-}"

export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$ROOT/.venv}"
export AMPFORMER_ENSEMBLE_WEIGHTS="${AMPFORMER_ENSEMBLE_WEIGHTS:-$ROOT/weights}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p "$ROOT/logs"
cd "$ROOT"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Fail in seconds rather than eight minutes in, if the GPU is newer than
# anything this torch build has kernels for.
uv run --no-sync python - <<'PYEOF'
import sys

import torch

capability = torch.cuda.get_device_capability()
arch = f"sm_{capability[0]}{capability[1]}"
supported = torch.cuda.get_arch_list()
print(f"torch {torch.__version__}, device {torch.cuda.get_device_name(0)} ({arch})")
print(f"built for: {', '.join(supported)}")
if arch not in supported:
    sys.exit(
        f"\nThis torch has no kernels for {arch}. Exclude the nodes with that "
        "GPU, as the #SBATCH --exclude line above does for Blackwell."
    )
PYEOF
echo

# shellcheck disable=SC2086
uv run --no-sync python scripts/control_check.py "$CONTROLS" \
    --device cuda \
    --apex-device cuda \
    --batch-size 64 \
    --save "$ROOT/logs/control_check_diffs_${SLURM_JOB_ID}.csv" \
    $CONTROL_ARGS
