"""Command line interface: ``ampformer-ensemble``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ampformer_ensemble import __version__
from ampformer_ensemble.weights import (
    DEFAULT_PROBES_DRIVE_FOLDER,
    DEFAULT_PROBES_HF_REPO,
    DEFAULT_PROBES_HF_REVISION,
    HF_REPO_ENV_VAR,
    default_weights_dir,
    fetch_apex,
    fetch_probes,
    fetch_probes_from_drive,
    fetch_probes_from_hf,
    status,
)


def _read_sequences(path: Path) -> list[str]:
    """Read sequences from a FASTA file, or one per line. ``-`` means stdin."""
    text = sys.stdin.read() if str(path) == "-" else path.read_text()

    if ">" in text:
        sequences: list[str] = []
        chunks: list[str] = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if chunks:
                    sequences.append("".join(chunks))
                chunks = []
            else:
                chunks.append(line.upper())
        if chunks:
            sequences.append("".join(chunks))
        return sequences

    return [line.strip().upper() for line in text.splitlines() if line.strip()]


def _cmd_fetch_weights(args: argparse.Namespace) -> int:
    weights_dir = args.weights_dir or default_weights_dir()
    if not args.apex_only:
        if args.drive:
            fetch_probes_from_drive(weights_dir, link=args.drive, force=args.force)
        elif args.probes_url or args.from_local:
            fetch_probes(
                weights_dir,
                base_url=args.probes_url,
                from_local=args.from_local,
                force=args.force,
            )
        else:
            # No source named: the project's Hugging Face repository.
            fetch_probes_from_hf(
                weights_dir,
                repo_id=args.hf_repo,
                revision=args.hf_revision,
                force=args.force,
            )
    if not args.probes_only:
        fetch_apex(weights_dir, force=args.force)
    print(f"\nWeights directory: {weights_dir}")
    for name, present in status(weights_dir).items():
        print(f"  {'ok     ' if present else 'MISSING'} {name}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    weights_dir = args.weights_dir or default_weights_dir()
    print(f"Weights directory: {weights_dir}")
    complete = True
    for name, present in status(weights_dir).items():
        print(f"  {'ok     ' if present else 'MISSING'} {name}")
        complete &= present
    return 0 if complete else 1


def _cmd_predict(args: argparse.Namespace) -> int:
    from ampformer_ensemble.predictor import EnsembleMIC

    sequences = _read_sequences(args.input)
    if not sequences:
        raise SystemExit(f"No sequences found in {args.input}")

    predictor = EnsembleMIC(
        weights_dir=args.weights_dir,
        device=args.device,
        batch_size=args.batch_size,
        apex_device=args.apex_device,
        apex_batch_size=args.apex_batch_size,
        chunk_size=args.chunk_size,
        include_apex=not args.no_apex,
        include_probes=not args.apex_only,
        auto_fetch=not args.no_auto_fetch,
    )
    print(f"Members: {', '.join(predictor.member_names)}", file=sys.stderr)
    print(f"{len(sequences)} sequences", file=sys.stderr)

    frame = predictor.predict(sequences, active_threshold_um=args.active_threshold)

    if args.output:
        frame.to_csv(args.output, index=False)
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        frame.to_csv(sys.stdout, index=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ampformer-ensemble", description=__doc__
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Where weights live (default: $AMPFORMER_ENSEMBLE_WEIGHTS or "
        "~/.cache/ampformer-ensemble/weights).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch-weights", help="Download the model weights.")
    fetch.add_argument(
        "--from-local",
        type=Path,
        default=None,
        help="Copy the probe .joblib files out of this directory instead of "
        "downloading them.",
    )
    fetch.add_argument(
        "--hf-repo",
        default=None,
        help=f"Hugging Face repo id holding the probes "
        f"(default: ${HF_REPO_ENV_VAR} or {DEFAULT_PROBES_HF_REPO}).",
    )
    fetch.add_argument(
        "--hf-revision",
        default=None,
        help=f"Tag, branch or commit to pin (default: "
        f"{DEFAULT_PROBES_HF_REVISION}).",
    )
    fetch.add_argument(
        "--probes-url",
        default=None,
        help="Base URL to download the probe .joblib files from, instead of "
        "Hugging Face.",
    )
    fetch.add_argument(
        "--drive",
        nargs="?",
        const=DEFAULT_PROBES_DRIVE_FOLDER,
        default=None,
        help="Fetch the probes from a shared Google Drive folder (link or id) "
        "instead of Hugging Face; bare --drive means the project's folder.",
    )
    fetch.add_argument("--apex-only", action="store_true", help="Only clone APEX.")
    fetch.add_argument(
        "--probes-only", action="store_true", help="Only fetch the probes."
    )
    fetch.add_argument("--force", action="store_true", help="Re-fetch what exists.")
    fetch.set_defaults(func=_cmd_fetch_weights)

    st = sub.add_parser("status", help="Show which weights are in place.")
    st.set_defaults(func=_cmd_status)

    pred = sub.add_parser("predict", help="Predict MICs for a FASTA or sequence list.")
    pred.add_argument("input", type=Path, help="FASTA, one-per-line file, or '-'.")
    pred.add_argument(
        "-o", "--output", type=Path, default=None, help="CSV to write (default stdout)."
    )
    pred.add_argument("--device", default=None, help='Torch device, e.g. "cuda".')
    pred.add_argument("--batch-size", type=int, default=256)
    pred.add_argument("--apex-device", default=None)
    pred.add_argument("--apex-batch-size", type=int, default=1024)
    pred.add_argument("--chunk-size", type=int, default=5000)
    pred.add_argument(
        "--active-threshold",
        type=float,
        default=32.0,
        help="MIC in uM below which a strain counts as covered.",
    )
    pred.add_argument(
        "--no-apex", action="store_true", help="Random forests only, no APEX."
    )
    pred.add_argument(
        "--apex-only", action="store_true", help="APEX only, no random forests."
    )
    pred.add_argument(
        "--no-auto-fetch",
        action="store_true",
        help="Fail instead of downloading missing weights (for nodes with no "
        "outbound network).",
    )
    pred.set_defaults(func=_cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
