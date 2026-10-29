"""Locating and fetching the model weights.

Nothing here is committed to the repository: the three random forests are about
159 MB and APEX's checkpoints about 1.7 GB. The probes live in a Hugging Face
model repository instead and are downloaded on first use; APEX is cloned from
its own upstream repository.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from ampformer_ensemble.apex import APEX_REPO_URL

#: Overrides where weights are looked for.
WEIGHTS_ENV_VAR = "AMPFORMER_ENSEMBLE_WEIGHTS"

#: The probe files the ensemble config refers to.
PROBE_FILES = ("pcats_rf.joblib", "esm2_rf.joblib", "hyformer_rf.joblib")

#: Shared Google Drive folder holding the three probes, kept as a fallback
#: source behind ``--drive``.
DEFAULT_PROBES_DRIVE_FOLDER = "1SuOhmzFEHmxI3qnMksA57RDKioxRMdRW"

#: The Hugging Face model repository holding the three probes, used when no
#: other source is named. Overridable so a fork can point elsewhere without
#: editing the package.
HF_REPO_ENV_VAR = "AMPFORMER_ENSEMBLE_HF_REPO"
DEFAULT_PROBES_HF_REPO = "Pankhil07/ampformer-ensemble-weights"

#: The revision pinned for downloads: a tag, branch or commit sha. A tag is
#: frozen in practice, so a prediction made today is reproducible from the same
#: revision later. ``main`` would not be -- it can be force-pushed.
DEFAULT_PROBES_HF_REVISION = "v1"

#: Every probe is a protocol-5 pickle, so a good file starts with these bytes.
#: A download can yield HTML instead of the file -- Google Drive serves a
#: scan-warning page for anything over ~100 MB, and a mistyped plain URL gets
#: an error page. Either would otherwise be saved under the .joblib name and
#: only fail later, deep inside joblib.load.
_PICKLE_MAGIC = b"\x80\x05"


def verify_probe_file(path: Path) -> None:
    """Raise unless *path* looks like one of the pickled probes."""
    with open(path, "rb") as handle:
        head = handle.read(2)

    if head == _PICKLE_MAGIC:
        return

    size = path.stat().st_size
    if head[:1] == b"<":
        raise RuntimeError(
            f"{path.name} is an HTML page, not a probe ({size} bytes). Either "
            "the URL is wrong and this is an error page, or the source is a "
            "Drive link serving its scan warning for a large file."
        )
    raise RuntimeError(
        f"{path.name} is not a pickled probe ({size} bytes, starts with "
        f"{head!r}). The download was truncated or the URL is wrong."
    )


def _drive_folder_id(link: str) -> str:
    """Accept a full Drive folder URL or a bare id."""
    link = str(link).strip()
    if "drive.google.com" not in link:
        return link
    # .../folders/<id>?usp=sharing  or  ...?id=<id>
    import re
    import urllib.parse as _urlparse

    match = re.search(r"/folders/([A-Za-z0-9_-]+)", link)
    if match:
        return match.group(1)
    query = _urlparse.parse_qs(_urlparse.urlparse(link).query)
    if "id" in query:
        return query["id"][0]
    raise ValueError(f"Could not find a folder id in {link!r}")


def fetch_probes_from_drive(
    weights_dir: str | Path | None = None,
    *,
    link: str | None = None,
    force: bool = False,
) -> Path:
    """Download the probes from a shared Google Drive folder.

    The folder must be shared with "Anyone with the link" and contain the three
    files named exactly as in :data:`PROBE_FILES`.
    """
    try:
        import gdown
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Downloading from Google Drive needs gdown. It is a dependency of "
            "this package, so `uv sync` installs it."
        ) from exc

    base = Path(weights_dir or default_weights_dir())
    base.mkdir(parents=True, exist_ok=True)

    if all((base / name).exists() for name in PROBE_FILES) and not force:
        print("All probes already present")
        return base

    folder_id = _drive_folder_id(link or DEFAULT_PROBES_DRIVE_FOLDER)
    print(f"Downloading probes from Google Drive folder {folder_id}...")
    gdown.download_folder(id=folder_id, output=str(base), quiet=False, use_cookies=False)

    missing = [name for name in PROBE_FILES if not (base / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"The Drive folder did not provide: {', '.join(missing)}. It must "
            f"contain all of {', '.join(PROBE_FILES)}, named exactly."
        )
    for name in PROBE_FILES:
        verify_probe_file(base / name)
        print(f"  verified {name}")
    return base


def default_probes_hf_repo() -> str:
    """The Hugging Face repo id to download probes from."""
    return os.environ.get(HF_REPO_ENV_VAR) or DEFAULT_PROBES_HF_REPO


def fetch_probes_from_hf(
    weights_dir: str | Path | None = None,
    *,
    repo_id: str | None = None,
    revision: str | None = None,
    force: bool = False,
) -> Path:
    """Download the probes from a Hugging Face model repository.

    The repo must hold the three files named exactly as in :data:`PROBE_FILES`.
    A private repo works too, as long as the caller is logged in (``hf auth
    login``) or ``$HF_TOKEN`` is set.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Downloading the probes needs huggingface-hub. It is a dependency "
            "of this package, so `uv sync` installs it."
        ) from exc

    base = Path(weights_dir or default_weights_dir())
    base.mkdir(parents=True, exist_ok=True)
    repo_id = repo_id or default_probes_hf_repo()
    revision = revision or DEFAULT_PROBES_HF_REVISION

    for name in PROBE_FILES:
        dest = base / name
        if dest.exists() and not force:
            print(f"{name} already present")
            continue

        print(f"Downloading {name} from {repo_id}@{revision}...")
        try:
            # local_dir puts the file at base/name rather than in the HF cache,
            # so the weights directory stays self-contained and movable.
            hf_hub_download(
                repo_id=repo_id,
                filename=name,
                revision=revision,
                local_dir=str(base),
            )
        except Exception as exc:
            # Matched by name rather than by class: importing
            # huggingface_hub.errors here would defeat the lazy import above.
            # A private repo reports "not found" to anyone without access, so
            # the raw message sends people hunting for a typo instead.
            if type(exc).__name__ not in ("RepositoryNotFoundError", "GatedRepoError"):
                raise
            raise PermissionError(
                f"Cannot read {repo_id}. Either it does not exist, or it is "
                "private and you have no access -- Hugging Face reports both "
                "the same way. If it is private, run `hf auth login` or set "
                "$HF_TOKEN, and ask the repo owner to add you. Point "
                f"somewhere else with ${HF_REPO_ENV_VAR}."
            ) from exc
        verify_probe_file(dest)
        print(f"  verified {name}")

    return base


def user_cache_dir() -> Path:
    """Where weights go when nothing else says otherwise."""
    cache = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(cache) / "ampformer-ensemble" / "weights"


def default_weights_dir() -> Path:
    """Where to look for weights, in order of precedence.

    1. ``$AMPFORMER_ENSEMBLE_WEIGHTS``, if set.
    2. ``./weights``, if it already exists -- the layout a cloned repository
       gets when the README is followed.
    3. ``~/.cache/ampformer-ensemble/weights``, which is also where
       ``fetch-weights`` downloads to.
    """
    env = os.environ.get(WEIGHTS_ENV_VAR)
    if env:
        return Path(env).expanduser()

    local = Path.cwd() / "weights"
    if local.is_dir():
        return local

    return user_cache_dir()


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

    Copy them from *from_local* (a directory that already holds them), or
    download each from ``<base_url>/<filename>``. With neither, fall through to
    the project's Hugging Face repository.
    """
    if not base_url and not from_local:
        return fetch_probes_from_hf(weights_dir, force=force)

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
            try:
                urllib.request.urlretrieve(url, tmp)  # noqa: S310
            except urllib.error.HTTPError as exc:
                tmp.unlink(missing_ok=True)
                if exc.code == 404:
                    raise FileNotFoundError(
                        f"{url} returned 404. Check the base URL serves all of "
                        f"{', '.join(PROBE_FILES)} under those exact names."
                    ) from exc
                raise
        verify_probe_file(tmp)
        tmp.replace(dest)

    return base


def missing_probes(weights_dir: str | Path | None = None) -> list[str]:
    """Which of :data:`PROBE_FILES` are not yet on disk."""
    base = Path(weights_dir or default_weights_dir())
    return [name for name in PROBE_FILES if not (base / name).exists()]


def ensure_probes(weights_dir: str | Path | None = None) -> Path:
    """Download the probes if they are not already there.

    This is what a prediction calls, so that a fresh clone works without a
    separate fetch step.
    """
    base = Path(weights_dir or default_weights_dir())
    missing = missing_probes(base)
    if not missing:
        return base

    print(
        f"{len(missing)} probe file(s) missing from {base}; downloading from "
        f"{default_probes_hf_repo()}@{DEFAULT_PROBES_HF_REVISION} (161 MB)."
    )
    return fetch_probes(base)


def ensure_apex(weights_dir: str | Path | None = None) -> Path:
    """Clone APEX if it is not already there."""
    base = Path(weights_dir or default_weights_dir())
    dest = base / "apex"
    if (dest / "trained_models").is_dir():
        return dest
    return fetch_apex(base, force=dest.exists())
