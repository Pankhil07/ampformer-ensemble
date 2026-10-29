#!/usr/bin/env python3
"""Check this package reproduces the research pipeline's control-set predictions.

`control_sel_predictions/` holds one `*_mic.csv` per control set, written by the
`ampformer` research pipeline: the sequence, then the aggregated ensemble pMIC
and MIC for each of the 11 strains. Re-predicting those sequences here and
diffing the pMIC columns checks the whole stack against a much broader slice of
sequence space than the 339 held-out peptides in `regression_check.py` --
negatives, shuffled controls, random peptides and UniProt fragments included.

Unlike `regression_check.py`, this judges by the largest difference rather than
by how many predictions moved. That script compares each member separately, and
a random forest is piecewise constant: its prediction is either bit-identical or
jumps across a split threshold, so counting how many moved is meaningful. Here
the comparison is against the *aggregated* ensemble, which includes APEX. APEX
is continuous, so its output differs by float noise on nearly every sequence
when the backend changes, and a count of what moved at all is ~100% however
healthy the run is. The informative question is whether anything moved *far*.

The full directory is ~241k sequences, so by default each file is sampled with
a fixed seed. Pass --all for everything.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ampformer_ensemble.predictor import EnsembleMIC
from ampformer_ensemble.targets import MIN_RESIDUES, STANDARD_AA


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        help="Directory of *_mic.csv files from the research pipeline.",
    )
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--device", default=None, help='e.g. "cpu" or "cuda"')
    parser.add_argument("--apex-device", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Sequences sampled per file (default 500). Ignored with --all.",
    )
    parser.add_argument(
        "--all", action="store_true", help="Use every sequence in every file."
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for the per-file sample."
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Check only these files (basenames, with or without .csv).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-2,
        help="Max absolute pMIC difference treated as agreement. The default "
        "of 0.01 pMIC is a 2.3%% change in MIC, still far inside the two-fold "
        "dilution steps MIC is measured in.",
    )
    parser.add_argument(
        "--max-exceeding-fraction",
        type=float,
        default=0.0,
        help="Fail if more than this fraction of predictions differ by more "
        "than --tolerance. The default of 0 means none may.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Write the per-sequence differences here as CSV.",
    )
    return parser.parse_args()


def load_reference(path: Path, targets: list[str]) -> pd.DataFrame | None:
    """Read one saved file, or return None if it is not one we can compare."""
    frame = pd.read_csv(path)
    frame.columns = [c.strip() for c in frame.columns]
    if "sequence" not in frame.columns:
        return None
    wanted = [f"{t} (pMIC)" for t in targets]
    if any(c not in frame.columns for c in wanted):
        return None
    return frame[["sequence", *wanted]]


def predictable(sequences: list[str]) -> np.ndarray:
    """Mask of sequences this package accepts, so one bad row cannot abort a file."""
    return np.array(
        [
            len(s) >= MIN_RESIDUES and not (set(s) - STANDARD_AA)
            for s in sequences
        ]
    )


def main() -> int:
    args = parse_args()

    paths = sorted(args.directory.glob("*_mic.csv"))
    if args.only:
        keep = {name.removesuffix(".csv") for name in args.only}
        paths = [p for p in paths if p.stem in keep]
    if not paths:
        print(f"No *_mic.csv files found in {args.directory}")
        return 1

    predictor = EnsembleMIC(
        weights_dir=args.weights_dir,
        device=args.device,
        apex_device=args.apex_device,
        batch_size=args.batch_size,
    )
    targets = predictor.targets
    print(f"members: {', '.join(predictor.member_names)}")
    print(f"{len(paths)} file(s) from {args.directory}\n", flush=True)

    rng = np.random.default_rng(args.seed)
    header = (
        f"{'file':42s} {'n':>6s} {'max diff':>10s} {'mean diff':>10s} "
        f"{'p99.9':>10s} {'over tol':>14s}  result"
    )
    print(header)
    print("-" * len(header), flush=True)

    failures: list[str] = []
    skipped: list[str] = []
    rows: list[pd.DataFrame] = []
    started = time.time()

    for path in paths:
        reference = load_reference(path, targets)
        if reference is None:
            skipped.append(f"{path.name}: no sequence/pMIC columns")
            continue

        sequences = [str(s).strip().upper() for s in reference["sequence"]]
        usable = predictable(sequences)
        if not usable.any():
            skipped.append(f"{path.name}: nothing predictable")
            continue
        reference = reference[usable].reset_index(drop=True)
        sequences = [s for s, ok in zip(sequences, usable) if ok]
        dropped = int((~usable).sum())

        if not args.all and len(sequences) > args.limit:
            picked = np.sort(
                rng.choice(len(sequences), size=args.limit, replace=False)
            )
            reference = reference.iloc[picked].reset_index(drop=True)
            sequences = [sequences[i] for i in picked]

        expected = reference[[f"{t} (pMIC)" for t in targets]].to_numpy(
            dtype=np.float64
        )
        predicted = predictor.predict_pmic(sequences)

        diff = np.abs(predicted - expected)
        exceeding = int((diff > args.tolerance).sum())
        fraction = exceeding / diff.size
        ok = fraction <= args.max_exceeding_fraction
        note = f" ({dropped} unpredictable dropped)" if dropped else ""
        print(
            f"{path.stem:42s} {len(sequences):6d} {diff.max():10.3e} "
            f"{diff.mean():10.3e} {np.quantile(diff, 0.999):10.3e} "
            f"{exceeding:6d}/{diff.size:<7d} {'ok' if ok else 'DIFFERS'}{note}",
            flush=True,
        )
        if not ok:
            failures.append(path.stem)

        if args.save is not None:
            rows.append(
                pd.DataFrame(
                    {
                        "file": path.stem,
                        "sequence": sequences,
                        "max_abs_pmic_diff": diff.max(axis=1),
                        "mean_abs_pmic_diff": diff.mean(axis=1),
                        "worst_target": [targets[i] for i in diff.argmax(axis=1)],
                    }
                )
            )

    print(f"\ntotal {time.time() - started:.1f}s", flush=True)

    for line in skipped:
        print(f"skipped {line}")

    if args.save is not None and rows:
        combined = pd.concat(rows, ignore_index=True)
        combined.sort_values("max_abs_pmic_diff", ascending=False, inplace=True)
        combined.to_csv(args.save, index=False)
        print(f"\nWrote per-sequence differences to {args.save}")

    if failures:
        print(
            f"\nFAIL: {len(failures)} file(s) have more than "
            f"{args.max_exceeding_fraction:.1%} of predictions differing by "
            f"more than {args.tolerance:g} pMIC: {', '.join(failures)}"
        )
        return 1
    print(
        f"\nPASS: every prediction agrees within {args.tolerance:g} pMIC "
        f"({10 ** args.tolerance - 1:.1%} in MIC)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
