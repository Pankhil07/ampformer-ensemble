"""The module-level wrappers must configure the predictor, not just call it."""

import ampformer_ensemble


def test_predictor_kwargs_reach_the_constructor(monkeypatch):
    """predict(device="cuda") used to be a TypeError; it must reach EnsembleMIC."""
    seen = {}

    class FakePredictor:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def predict(self, sequences, *, active_threshold_um):
            return ("frame", sequences, active_threshold_um)

        def predict_matrix(self, sequences):
            return ("matrix", sequences)

    monkeypatch.setattr(ampformer_ensemble, "EnsembleMIC", FakePredictor)
    monkeypatch.setattr(ampformer_ensemble, "_DEFAULT", None)
    monkeypatch.setattr(ampformer_ensemble, "_DEFAULT_KWARGS", None)

    out = ampformer_ensemble.predict(["AAA"], device="cuda", apex_device="cuda")
    assert seen == {"device": "cuda", "apex_device": "cuda"}
    assert out == ("frame", ["AAA"], ampformer_ensemble.ACTIVE_MIC_THRESHOLD_UM)

    seen.clear()
    out = ampformer_ensemble.predict_matrix(["AAA"], device="cuda")
    assert seen == {"device": "cuda"}
    assert out == ("matrix", ["AAA"])


def test_active_threshold_still_goes_to_the_call_not_the_constructor(monkeypatch):
    seen = {}

    class FakePredictor:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def predict(self, sequences, *, active_threshold_um):
            return active_threshold_um

    monkeypatch.setattr(ampformer_ensemble, "EnsembleMIC", FakePredictor)
    monkeypatch.setattr(ampformer_ensemble, "_DEFAULT", None)
    monkeypatch.setattr(ampformer_ensemble, "_DEFAULT_KWARGS", None)

    assert ampformer_ensemble.predict(["AAA"], active_threshold_um=16) == 16
    assert seen == {}


def test_the_same_configuration_is_not_rebuilt(monkeypatch):
    """Reloading four members per call is the slow path this avoids."""
    built = []

    class FakePredictor:
        def __init__(self, **kwargs):
            built.append(kwargs)

    monkeypatch.setattr(ampformer_ensemble, "EnsembleMIC", FakePredictor)
    monkeypatch.setattr(ampformer_ensemble, "_DEFAULT", None)
    monkeypatch.setattr(ampformer_ensemble, "_DEFAULT_KWARGS", None)

    first = ampformer_ensemble.get_predictor(device="cuda")
    again = ampformer_ensemble.get_predictor(device="cuda")
    assert first is again
    assert built == [{"device": "cuda"}]

    # A different configuration does rebuild.
    other = ampformer_ensemble.get_predictor(device="cpu")
    assert other is not first
    assert built == [{"device": "cuda"}, {"device": "cpu"}]

    # No arguments means "whatever is already built", not a rebuild.
    assert ampformer_ensemble.get_predictor() is other
    assert len(built) == 2
