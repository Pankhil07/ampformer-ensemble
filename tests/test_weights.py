"""Finding and fetching weights; the failure mode is a file that looks fine."""

import sys
from pathlib import Path

import pytest

from ampformer_ensemble.weights import _drive_folder_id, verify_probe_file


def _stub_hf(monkeypatch, download):
    """Replace huggingface_hub, which fetch_probes_from_hf imports lazily."""
    module = type(sys)("huggingface_hub")
    module.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)


@pytest.mark.parametrize(
    "link",
    [
        "https://drive.google.com/drive/folders/1AbC_dEf-GhIjK?usp=sharing",
        "https://drive.google.com/drive/u/0/folders/1AbC_dEf-GhIjK",
        "https://drive.google.com/open?id=1AbC_dEf-GhIjK",
        "1AbC_dEf-GhIjK",
    ],
)
def test_folder_id_is_recovered_from_every_link_shape(link):
    assert _drive_folder_id(link) == "1AbC_dEf-GhIjK"


def test_unparseable_drive_link_is_rejected():
    with pytest.raises(ValueError, match="Could not find a folder id"):
        _drive_folder_id("https://drive.google.com/drive/my-drive")


def test_a_real_pickle_header_passes(tmp_path):
    good = tmp_path / "pcats_rf.joblib"
    good.write_bytes(b"\x80\x05\x95\xef\x06\x00\x00\x00rest of the forest")
    verify_probe_file(good)  # does not raise


def test_a_drive_scan_warning_page_is_caught(tmp_path):
    """Drive serves this instead of the file for anything over ~100 MB."""
    page = tmp_path / "pcats_rf.joblib"
    page.write_bytes(b"<!DOCTYPE html><html><head><title>Google Drive")

    with pytest.raises(RuntimeError, match="is an HTML page"):
        verify_probe_file(page)


def test_a_truncated_download_is_caught(tmp_path):
    stub = tmp_path / "esm2_rf.joblib"
    stub.write_bytes(b"\x1f\x8b\x08\x00")

    with pytest.raises(RuntimeError, match="not a pickled probe"):
        verify_probe_file(stub)


def test_weights_dir_precedence(tmp_path, monkeypatch):
    """Env var, then ./weights if present, then the user cache."""
    from ampformer_ensemble.weights import (
        WEIGHTS_ENV_VAR,
        default_weights_dir,
        user_cache_dir,
    )

    monkeypatch.delenv(WEIGHTS_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)

    # Nothing local: fall through to the cache.
    assert default_weights_dir() == user_cache_dir()

    # A ./weights directory wins over the cache.
    (tmp_path / "weights").mkdir()
    assert default_weights_dir() == tmp_path / "weights"

    # The environment variable beats both.
    monkeypatch.setenv(WEIGHTS_ENV_VAR, str(tmp_path / "elsewhere"))
    assert default_weights_dir() == tmp_path / "elsewhere"


def test_probes_come_from_hugging_face_by_default(tmp_path, monkeypatch):
    """No source named means the pinned HF revision, not Drive or a URL."""
    from ampformer_ensemble import weights

    asked = []

    def fake_download(*, repo_id, filename, revision, local_dir):
        asked.append((repo_id, filename, revision))
        (Path(local_dir) / filename).write_bytes(b"\x80\x05 a forest")

    monkeypatch.setattr(weights, "DEFAULT_PROBES_HF_REPO", "acme/probes")
    monkeypatch.delenv(weights.HF_REPO_ENV_VAR, raising=False)
    _stub_hf(monkeypatch, fake_download)
    weights.fetch_probes(tmp_path)

    assert asked == [
        ("acme/probes", name, weights.DEFAULT_PROBES_HF_REVISION)
        for name in weights.PROBE_FILES
    ]
    assert not weights.missing_probes(tmp_path)


def test_the_hf_repo_can_be_overridden_by_environment(monkeypatch):
    from ampformer_ensemble import weights

    monkeypatch.setenv(weights.HF_REPO_ENV_VAR, "someone-else/probes")
    assert weights.default_probes_hf_repo() == "someone-else/probes"

    monkeypatch.delenv(weights.HF_REPO_ENV_VAR)
    assert weights.default_probes_hf_repo() == weights.DEFAULT_PROBES_HF_REPO


def test_ensure_probes_downloads_only_what_is_missing(tmp_path, monkeypatch):
    from ampformer_ensemble import weights

    (tmp_path / "pcats_rf.joblib").write_bytes(b"\x80\x05 already here")
    downloaded = []

    def fake_download(*, repo_id, filename, revision, local_dir):
        downloaded.append(filename)
        (Path(local_dir) / filename).write_bytes(b"\x80\x05 a forest")

    _stub_hf(monkeypatch, fake_download)
    weights.ensure_probes(tmp_path)

    assert downloaded == ["esm2_rf.joblib", "hyformer_rf.joblib"]


def test_ensure_probes_is_a_no_op_once_they_are_all_there(tmp_path, monkeypatch):
    from ampformer_ensemble import weights

    for name in weights.PROBE_FILES:
        (tmp_path / name).write_bytes(b"\x80\x05 a forest")

    def explode(**kwargs):  # pragma: no cover - must not run
        raise AssertionError("downloaded although every probe was present")

    _stub_hf(monkeypatch, explode)
    assert weights.ensure_probes(tmp_path) == tmp_path


def test_a_404_from_probes_url_names_the_files_it_wanted(tmp_path, monkeypatch):
    from ampformer_ensemble import weights

    def not_found(url, dest):
        raise weights.urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(weights.urllib.request, "urlretrieve", not_found)

    with pytest.raises(FileNotFoundError, match="pcats_rf.joblib"):
        weights.fetch_probes(tmp_path, base_url="https://example.invalid/w")
    # The half-written file is cleaned up rather than left to fail a later run.
    assert list(tmp_path.iterdir()) == []


def test_a_private_repo_explains_itself(tmp_path, monkeypatch):
    """Hugging Face says "not found" for a private repo, which misleads."""
    from ampformer_ensemble import weights

    class RepositoryNotFoundError(Exception):
        pass

    def refuse(**kwargs):
        raise RepositoryNotFoundError("401 Client Error. Repository Not Found")

    _stub_hf(monkeypatch, refuse)

    with pytest.raises(PermissionError, match="private and you have no access"):
        weights.fetch_probes(tmp_path)


def test_an_unrelated_hf_failure_is_not_swallowed(tmp_path, monkeypatch):
    from ampformer_ensemble import weights

    def explode(**kwargs):
        raise OSError("disk full")

    _stub_hf(monkeypatch, explode)

    with pytest.raises(OSError, match="disk full"):
        weights.fetch_probes(tmp_path)
