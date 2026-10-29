#!/bin/bash
# Predict MICs for a FASTA file on a GPU node.
# Submit with: sbatch slurm/predict.sh peptides.fasta predictions.csv
#SBATCH -J ampformer_ensemble_predict
# torch is pinned to a cu118 build, whose newest kernels are Hopper
# (sm_90). Asking for an untyped GPU can land on a Blackwell b300 node,
# where every CUDA call dies with "no kernel image is available".
#SBATCH -p gpu_p
#SBATCH --qos gpu_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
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
