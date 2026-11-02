#!/bin/bash
# End-to-end check: load all four members and predict for a handful of peptides.
# Submit with: sbatch slurm/verify.sh
#SBATCH -J ampformer_ensemble_verify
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

# The module-level wrappers are a separate code path from EnsembleMIC, and the
# one most people use. They silently ignored device= until they were fixed, so
# check on real hardware that the configuration actually lands.
uv run --no-sync python - <<'PYEOF'
import warnings

import numpy as np
import torch

import ampformer_ensemble
from ampformer_ensemble import TARGETS, predict, predict_matrix

assert torch.cuda.is_available(), "this check is pointless without a GPU"
sequences = ["GIGKFLHSAKKFGKAFVGEIMNS", "AAAAAAAAAA"]

# Defaults are CPU even here, and must say so.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    ampformer_ensemble.get_predictor()._warn_if_gpu_idle()
assert any("will run on CPU" in str(w.message) for w in caught), (
    "no warning that the GPU is idle"
)
print("idle-GPU warning fires on a GPU node")

# predict() must reach the constructor, not raise TypeError.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    frame = predict(sequences, device="cuda", apex_device="cuda")
assert not [w for w in caught if "will run on CPU" in str(w.message)], (
    "warned about CPU although cuda was requested"
)

predictor = ampformer_ensemble.get_predictor()
assert predictor.device == "cuda", predictor.device
assert predictor.apex_device == "cuda", predictor.apex_device
# pcats is modlamp descriptor arithmetic with no device of its own, so only
# the neural featurizers are expected to move.
moved = 0
for member in predictor._load_members():
    if not hasattr(member.featurizer, "device"):
        print(f"  {member.name:14s} CPU-only featurizer, nothing to move")
        continue
    device = member.featurizer.device
    assert str(device).startswith("cuda"), f"{member.name} on {device}"
    print(f"  {member.name:14s} on {device}")
    moved += 1
assert moved, "no featurizer had a device attribute; the check proved nothing"
print(f"predict(device='cuda') configured {moved} neural featurizer(s)")

# Asking again must reuse the loaded predictor rather than reloading members.
assert ampformer_ensemble.get_predictor(device="cuda", apex_device="cuda") is predictor
print("same configuration reuses the built predictor")

# And the matrix wrapper agrees with the frame.
matrix = predict_matrix(sequences, device="cuda", apex_device="cuda")
assert np.allclose(matrix, frame[[f"{t} (uM)" for t in TARGETS]].to_numpy())
print("predict_matrix agrees with predict")

# A threshold change must not rebuild the predictor.
predict(sequences, active_threshold_um=16)
assert ampformer_ensemble.get_predictor() is predictor
print("active_threshold_um does not rebuild")

print("\nPASS: the module-level API honours device= on real hardware")
PYEOF
