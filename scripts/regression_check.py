#!/usr/bin/env python3
"""Check this package reproduces the research pipeline's saved test predictions.

`test_predictions.npz`, written when the ensemble was trained, holds the 339
held-out sequences together with every member's prediction and the aggregated
result. Re-predicting those sequences here and diffing against the stored arrays
checks the featurizers, the probe loading and the APEX wrapper all at once.

Small differences are expected when the original run used a GPU and this one
does not: float arithmetic differs by backend.

Max absolute difference is the wrong statistic for the random-forest members.
A forest is piecewise constant, so a tiny embedding perturbation changes
nothing at all for almost every prediction, but occasionally pushes one sample
across one node's split threshold and produces a single discrete jump. The
telling measure is therefore how *many* predictions moved, not how far the
worst one moved. A real disagreement -- a wrong featurizer, a mismatched
checkpoint, misaligned columns -- moves most of them.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from ampformer_ensemble.predictor import EnsembleMIC

MEMBER_KEYS = {
    "pcats_rf": "member_pcats_rf",
    "esm2_rf": "member_esm2_rf",
    "hyformer_rf": "member_hyformer_rf",
    "apex": "member_apex",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, help="Path to test_predictions.npz")
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--device", default=None, help='e.g. "cpu" or "cuda"')
    parser.add_argument("--apex-device", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N.")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-2,
        help="Max absolute pMIC difference treated as agreement. The default "
        "of 0.01 pMIC is a 2.3%% change in MIC, still far inside the two-fold "
        "dilution steps MIC is measured in.",
    )
    parser.add_argument(
        "--max-differing-fraction",
        type=float,
        default=0.01,
        help="Fail if more than this fraction of predictions moved at all.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Write the recomputed member predictions here for later analysis.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    saved = np.load(args.npz, allow_pickle=True)

    sequences = [str(s) for s in saved["sequences"]]
    if args.limit:
        sequences = sequences[: args.limit]
    n = len(sequences)
    print(f"{n} sequences from {args.npz}\n", flush=True)

    predictor = EnsembleMIC(
        weights_dir=args.weights_dir,
        device=args.device,
        apex_device=args.apex_device,
        batch_size=args.batch_size,
    )

    if list(saved["target_columns"]) != predictor.targets:
        print("FAIL: target columns differ from the saved run")
        return 1

    # Predict each member separately so a disagreement names the member.
    started = time.time()
    members: dict[str, np.ndarray] = {}
    for member in predictor._load_members():
        t0 = time.time()
        X = member.featurizer.featurize(sequences)
        members[member.name] = np.asarray(
            member.probe.predict(X), dtype=np.float64
        )
        print(f"  {member.name:14s} {time.time() - t0:7.1f}s", flush=True)

    t0 = time.time()
    apex_frame = predictor._load_apex().predict(sequences)
    members["apex"] = predictor._align_apex_columns(apex_frame)
    print(f"  {'apex':14s} {time.time() - t0:7.1f}s", flush=True)
    print(f"  total {time.time() - started:.1f}s\n", flush=True)

    failures = []
    header = (
        f"{'member':16s} {'max abs diff':>13s} {'mean abs diff':>14s} "
        f"{'moved':>13s}  result"
    )
    print(header)
    for name, key in MEMBER_KEYS.items():
        reference = np.asarray(saved[key], dtype=np.float64)[:n]
        diff = np.abs(members[name] - reference)

        # "Moved" counts predictions that changed by more than float noise.
        moved = int((diff > 1e-9).sum())
        fraction = moved / diff.size
        ok = (
            diff.max() <= args.tolerance
            and fraction <= args.max_differing_fraction
        )
        print(
            f"{name:16s} {diff.max():13.3e} {diff.mean():14.3e} "
            f"{moved:6d}/{diff.size:<6d}  {'ok' if ok else 'DIFFERS'}"
        )
        if not ok:
            failures.append(name)

    aggregated = predictor._aggregate([members[name] for name in MEMBER_KEYS])
    reference = np.asarray(saved["ensemble_with_apex"], dtype=np.float64)[:n]
    diff = np.abs(aggregated - reference)
    moved = int((diff > 1e-9).sum())
    ok = diff.max() <= args.tolerance
    print(
        f"\n{'ensemble':16s} {diff.max():13.3e} {diff.mean():14.3e} "
        f"{moved:6d}/{diff.size:<6d}  {'ok' if ok else 'DIFFERS'}"
    )
    if not ok:
        failures.append("ensemble")

    # The public API should agree with the member-level path above.
    frame = predictor.predict(sequences)
    from ampformer_ensemble.predictor import pmic_to_mic_um

    expected_um = pmic_to_mic_um(reference)
    api_um = frame[[f"{t} (uM)" for t in predictor.targets]].to_numpy()
    relative = np.abs(api_um - expected_um) / np.maximum(expected_um, 1e-12)
    print(f"\npredict() vs saved, max relative MIC difference: {relative.max():.3e}")
    print(
        f"geomean MIC range: {frame['geomean_mic_uM'].min():.3g} to "
        f"{frame['geomean_mic_uM'].max():.3g} uM"
    )
    print(
        "n_active_strains (<32 uM) distribution: "
        f"{np.bincount(frame['n_active_strains'], minlength=12).tolist()}"
    )

    if args.save:
        np.savez_compressed(
            args.save, sequences=np.array(sequences, dtype=object), **members
        )
        print(f"\nSaved recomputed member predictions to {args.save}")

    if failures:
        print(f"\nFAIL: {', '.join(failures)} differ beyond {args.tolerance:g}")
        return 1
    print(
        f"\nPASS: every member agrees within {args.tolerance:g} pMIC, with at "
        f"most {args.max_differing_fraction:.1%} of predictions moved at all"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
