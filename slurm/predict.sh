#!/bin/bash
# Predict MICs for a FASTA file on a GPU node.
# Submit with: sbatch slurm/predict.sh peptides.fasta predictions.csv
#SBATCH -J ampformer_ensemble_predict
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
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

INPUT="${1:?usage: sbatch slurm/predict.sh <input.fasta> [output.csv]}"
OUTPUT="${2:-predictions.csv}"

ROOT="${ROOT:-/lustre/groups/aih/gawade.pankhil/ampformer-ensemble}"
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$ROOT/.venv}"
export AMPFORMER_ENSEMBLE_WEIGHTS="${AMPFORMER_ENSEMBLE_WEIGHTS:-$ROOT/weights}"
export PYTHONUNBUFFERED=1

mkdir -p "$ROOT/logs"
cd "$ROOT"

uv run --no-sync ampformer-ensemble predict "$INPUT" \
  --output "$OUTPUT" \
  --device cuda \
  --apex-device cuda \
  --batch-size 256 \
  --apex-batch-size 1024
