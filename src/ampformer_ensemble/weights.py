"""Locating and fetching the model weights.

Nothing here is committed to the repository: the three random forests are about
159 MB and APEX's checkpoints about 1.7 GB.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

from ampformer_ensemble.apex import APEX_REPO_URL

#: Overrides where weights are looked for.
WEIGHTS_ENV_VAR = "AMPFORMER_ENSEMBLE_WEIGHTS"

#: The probe files the ensemble config refers to.
PROBE_FILES = ("pcats_rf.joblib", "esm2_rf.joblib", "hyformer_rf.joblib")


def default_weights_dir() -> Path:
    """``$AMPFORMER_ENSEMBLE_WEIGHTS``, else ``~/.cache/ampformer-ensemble/weights``."""
    env = os.environ.get(WEIGHTS_ENV_VAR)
    if env:
        return Path(env).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(cache) / "ampformer-ensemble" / "weights"


def status(weights_dir: str | Path | None = None) -> dict[str, bool]:
    """Report which pieces are already present."""
    base = Path(weights_dir or default_weights_dir())
    present = {name: (base / name).exists() for name in PROBE_FILES}
    present["apex"] = (base / "apex" / "trained_models").is_dir()
    return present


def fetch_apex(weights_dir: str | Path | None = None, *, force: bool = False) -> Path:
    """Clone the APEX repository into ``<weights_dir>/apex``."""
    base = Path(weights_dir or default_weights_dir())
    dest = base / "apex"

    if dest.exists() and not force:
        print(f"APEX already present at {dest}")
        return dest
    if dest.exists():
        shutil.rmtree(dest)

    base.mkdir(parents=True, exist_ok=True)
    print(f"Cloning APEX from {APEX_REPO_URL} into {dest} (~1.7 GB)...")
    subprocess.run(
        ["git", "clone", "--depth", "1", APEX_REPO_URL, str(dest)], check=True
    )
    return dest


def fetch_probes(
    weights_dir: str | Path | None = None,
    *,
    base_url: str | None = None,
    from_local: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Put the three probe ``.joblib`` files in place.

    Either copy them from *from_local* (a directory that already holds them) or
    download each from ``<base_url>/<filename>``.
    """
    if not base_url and not from_local:
        raise ValueError(
            "Provide either --from-local <dir> or --probes-url <base url>. "
            "The probe weights are too large to ship in the repository."
        )

    base = Path(weights_dir or default_weights_dir())
    base.mkdir(parents=True, exist_ok=True)

    for name in PROBE_FILES:
        dest = base / name
        if dest.exists() and not force:
            print(f"{name} already present")
            continue

        tmp = dest.with_suffix(dest.suffix + ".part")
        if from_local:
            source = Path(from_local).expanduser() / name
            if not source.exists():
                raise FileNotFoundError(f"No {name} in {from_local}")
            print(f"Copying {name} from {source}...")
            shutil.copyfile(source, tmp)
        else:
            url = f"{str(base_url).rstrip('/')}/{name}"
            print(f"Downloading {name} from {url}...")
            urllib.request.urlretrieve(url, tmp)  # noqa: S310
        tmp.replace(dest)

    return base
