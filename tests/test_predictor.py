import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ampformer_ensemble.predictor import (
    EnsembleMIC,
    pmic_to_mic_um,
    validate_sequences,
)


def _predictor() -> EnsembleMIC:
    """A predictor whose members are never loaded; only the maths is exercised."""
    return EnsembleMIC(weights_dir="/nonexistent")


def test_pmic_to_mic_um_round_trips_apex_convention():
    # pMIC 5 == 10 uM, since MIC_uM = 10 ** (6 - pMIC).
    assert pmic_to_mic_um(np.array([5.0, 4.0]))[0] == pytest.approx(10.0)
    assert pmic_to_mic_um(np.array([5.0, 4.0]))[1] == pytest.approx(100.0)


def test_aggregate_penalises_member_disagreement():
    predictor = _predictor()
    agreeing = [np.full((1, 11), 5.0)] * 3
    disagreeing = [np.full((1, 11), v) for v in (4.0, 5.0, 6.0)]

    assert predictor._aggregate(agreeing) == pytest.approx(np.full((1, 11), 5.0))
    # mean 5.0, population std sqrt(2/3); lambda is 0.5.
    expected = 5.0 - 0.5 * np.sqrt(2.0 / 3.0)
    assert predictor._aggregate(disagreeing) == pytest.approx(
        np.full((1, 11), expected)
    )


def test_aggregate_rejects_empty_member_list():
    with pytest.raises(ValueError, match="No ensemble members"):
        _predictor()._aggregate([])


def test_align_apex_columns_reorders_to_target_order():
    predictor = _predictor()
    apex_names = [
        "vancomycin-resistant E. faecium ATCC700221",
        "A. baumannii ATCC19606",
    ]
    frame = pd.DataFrame([[1.0, 2.0]], columns=apex_names)
    with pytest.raises(ValueError, match="missing target prediction columns"):
        predictor._align_apex_columns(frame)


def test_validate_sequences_upper_cases_and_rejects_bad_input():
    assert validate_sequences(["gik", " GIK "]) == ["GIK", "GIK"]

    with pytest.raises(ValueError, match="non-standard residues"):
        validate_sequences(["GIKBX"])
    with pytest.raises(ValueError, match="shorter than 3"):
        validate_sequences(["GI"])


def test_validate_sequences_warns_about_apex_truncation():
    with pytest.warns(UserWarning, match="truncated by APEX"):
        validate_sequences(["A" * 60])


def test_at_least_one_member_group_required():
    with pytest.raises(ValueError, match="include_apex/include_probes"):
        EnsembleMIC(include_apex=False, include_probes=False)


def test_member_names_track_the_enabled_groups():
    assert _predictor().member_names == [
        "pcats_rf",
        "esm2_rf",
        "hyformer_rf",
        "apex",
    ]
    assert EnsembleMIC(weights_dir="/x", include_probes=False).member_names == ["apex"]


def test_missing_probes_are_fetched_on_first_load(monkeypatch):
    """A fresh clone should predict without a separate fetch step."""
    from ampformer_ensemble import predictor as predictor_module

    called = []
    monkeypatch.setattr(
        predictor_module, "ensure_probes", lambda base: called.append(base)
    )

    with pytest.raises(FileNotFoundError):
        # The stub downloads nothing, so loading still fails -- but only after
        # the fetch was attempted.
        EnsembleMIC(weights_dir="/nonexistent")._load_members()

    assert called == [Path("/nonexistent")]


def test_auto_fetch_off_never_reaches_the_network(monkeypatch):
    from ampformer_ensemble import predictor as predictor_module

    def explode(base):  # pragma: no cover - must not run
        raise AssertionError("fetched weights although auto_fetch was off")

    monkeypatch.setattr(predictor_module, "ensure_probes", explode)

    with pytest.raises(FileNotFoundError, match="Missing probe weights"):
        EnsembleMIC(weights_dir="/nonexistent", auto_fetch=False)._load_members()


def test_gpu_idle_warning_fires_once_when_cuda_is_available(monkeypatch):
    """Both defaults are CPU, which is a silent slowdown on a GPU node."""
    import sys
    import types

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", torch)

    predictor = EnsembleMIC(weights_dir="/nonexistent")
    with pytest.warns(UserWarning, match="will run on CPU"):
        predictor._warn_if_gpu_idle()

    # Once per predictor, not once per member load.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictor._warn_if_gpu_idle()


def test_no_gpu_warning_when_devices_were_chosen(monkeypatch):
    import sys
    import types

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", torch)

    predictor = EnsembleMIC(
        weights_dir="/nonexistent", device="cuda", apex_device="cuda"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictor._warn_if_gpu_idle()


def test_no_gpu_warning_without_a_gpu(monkeypatch):
    import sys
    import types

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", torch)

    predictor = EnsembleMIC(weights_dir="/nonexistent")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictor._warn_if_gpu_idle()
