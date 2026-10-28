#!/bin/bash
# CPU regression check: re-predict the 339 held-out sequences and diff every
# member against the research pipeline's saved predictions.
# Submit with: sbatch slurm/verify_cpu.sh
#SBATCH -J ampformer_ensemble_verify
#SBATCH -p cpu_p
#SBATCH --qos cpu_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

ROOT="${ROOT:-/lustre/groups/aih/gawade.pankhil/ampformer-ensemble}"
RESEARCH="${RESEARCH:-/lustre/groups/aih/gawade.pankhil/ampformer}"
NPZ="${NPZ:-$RESEARCH/results/checkpoints/predictors/apex_new_hyf_final/test_predictions.npz}"

export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$ROOT/.venv}"
export AMPFORMER_ENSEMBLE_WEIGHTS="${AMPFORMER_ENSEMBLE_WEIGHTS:-$ROOT/weights}"
export PYTHONUNBUFFERED=1

# Both checkpoints are already in the HuggingFace cache, so stay offline rather
# than stalling on a network the compute nodes may not have.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Keep BLAS from oversubscribing the allocated cores.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p "$ROOT/logs"
cd "$ROOT"

echo "host: $(hostname)  cpus: $OMP_NUM_THREADS"
echo "weights: $AMPFORMER_ENSEMBLE_WEIGHTS"
echo

uv run --no-sync python scripts/regression_check.py "$NPZ" \
  --device cpu \
  --apex-device cpu \
  --batch-size 64 \
  --tolerance 1e-2 \
  --save logs/recomputed_members.npz
