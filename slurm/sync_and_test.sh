#!/bin/bash
# Re-resolve the lock, sync the environment and run the suite, all off the
# login node.
# Submit with: sbatch slurm/sync_and_test.sh
#SBATCH -J ampformer_ensemble_sync_test
#SBATCH -p cpu_p
#SBATCH --qos cpu_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

ROOT="${ROOT:-/lustre/groups/aih/gawade.pankhil/ampformer-ensemble}"
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$ROOT/.venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/lustre/groups/aih/gawade.pankhil/.uv-cache}"
export AMPFORMER_ENSEMBLE_WEIGHTS="${AMPFORMER_ENSEMBLE_WEIGHTS:-$ROOT/weights}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p "$ROOT/logs"
cd "$ROOT"

echo "== uv lock =="
uv lock
echo
echo "== uv sync =="
uv sync --extra dev
echo
echo "== pytest =="
uv run --no-sync pytest -q
