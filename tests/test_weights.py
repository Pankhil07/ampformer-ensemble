"""The Drive download path, whose failure mode is a file that looks fine."""

import pytest

from ampformer_ensemble.weights import _drive_folder_id, verify_probe_file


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
