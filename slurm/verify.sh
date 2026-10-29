#!/bin/bash
# End-to-end check: load all four members and predict for a handful of peptides.
# Submit with: sbatch slurm/verify.sh
#SBATCH -J ampformer_ensemble_verify
# torch is pinned to a cu118 build, whose newest kernels are Hopper
# (sm_90). Asking for an untyped GPU can land on a Blackwell b300 node,
# where every CUDA call dies with "no kernel image is available".
#SBATCH -p gpu_p
#SBATCH --qos gpu_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

ROOT="${ROOT:-/lustre/groups/aih/gawade.pankhil/ampformer-ensemble}"
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$ROOT/.venv}"
export AMPFORMER_ENSEMBLE_WEIGHTS="${AMPFORMER_ENSEMBLE_WEIGHTS:-$ROOT/weights}"
export PYTHONUNBUFFERED=1

mkdir -p "$ROOT/logs"
cd "$ROOT"

uv run --no-sync python - <<'PYEOF'
import numpy as np
import pandas as pd

from ampformer_ensemble import TARGETS, EnsembleMIC

sequences = [
    "GIGKFLHSAKKFGKAFVGEIMNS",                  # magainin 2
    "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK",    # LL-37
    "AAAAAAAAAA",                               # inactive control
]

predictor = EnsembleMIC(device="cuda", apex_device="cuda", batch_size=64)
print("members:", predictor.member_names, flush=True)

frame = predictor.predict(sequences)
pd.set_option("display.width", 200)
print(
    frame[
        ["sequence", "length", "geomean_mic_uM", "n_active_strains", "n_strains"]
    ].to_string(index=False)
)
print()
print(frame[[f"{t} (uM)" for t in TARGETS]].round(2).to_string(index=False))

matrix = predictor.predict_matrix(sequences)
assert matrix.shape == (len(sequences), 11), matrix.shape
assert np.allclose(matrix, frame[[f"{t} (uM)" for t in TARGETS]].to_numpy())
print("\npredict_matrix agrees with the frame:", matrix.shape, matrix.dtype)
PYEOF
