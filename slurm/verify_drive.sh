#!/bin/bash
# Confirm the shared Drive folder really serves the three probes, and that what
# it serves is byte-identical to the trained files on lustre.
# Submit with: sbatch slurm/verify_drive.sh
#SBATCH -J ampformer_ensemble_drive
#SBATCH -p cpu_p
#SBATCH --qos cpu_normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail

ROOT="${ROOT:-/lustre/groups/aih/gawade.pankhil/ampformer-ensemble}"
ORIGINALS="${ORIGINALS:-/lustre/groups/aih/gawade.pankhil/ampformer/results/checkpoints/predictors/apex_new_hyf_final}"
SCRATCH="$ROOT/logs/drive_check_$SLURM_JOB_ID"

export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$ROOT/.venv}"
export PYTHONUNBUFFERED=1

mkdir -p "$ROOT/logs" "$SCRATCH"
cd "$ROOT"
trap 'rm -rf "$SCRATCH"' EXIT

echo "== running the test suite =="
uv run --no-sync pytest -q
echo

echo "== downloading from the shared Drive folder into a scratch dir =="
uv run --no-sync ampformer-ensemble --weights-dir "$SCRATCH" fetch-weights \
    --probes-only --drive
echo

echo "== comparing against the originals on lustre =="
uv run --no-sync python - "$SCRATCH" "$ORIGINALS" <<'PYEOF'
import hashlib
import sys
from pathlib import Path

from ampformer_ensemble.weights import PROBE_FILES

downloaded, originals = Path(sys.argv[1]), Path(sys.argv[2])


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


failures = []
for name in PROBE_FILES:
    got, want = downloaded / name, originals / name
    if not got.exists():
        print(f"{name:20s} MISSING from the Drive folder")
        failures.append(name)
        continue
    a, b = sha256(got), sha256(want)
    ok = a == b
    print(
        f"{name:20s} {got.stat().st_size:>10,} bytes  sha256 {a[:16]}...  "
        f"{'identical' if ok else 'DIFFERS from ' + b[:16]}"
    )
    if not ok:
        failures.append(name)

if failures:
    print(f"\nFAIL: {', '.join(failures)}")
    sys.exit(1)
print("\nPASS: the Drive folder serves the trained probes, byte for byte")
PYEOF
