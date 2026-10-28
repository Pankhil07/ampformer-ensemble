import io
import pickle
import sys

from ampformer_ensemble._compat import install_legacy_aliases
from ampformer_ensemble.probes import RFProbe, _NaNTolerantRegressor


def test_legacy_module_names_resolve_to_our_classes():
    install_legacy_aliases()
    install_legacy_aliases()  # idempotent

    assert sys.modules["ampformer.probes.rf"].RFProbe is RFProbe
    assert (
        sys.modules["ampformer.probes._base"]._NaNTolerantRegressor
        is _NaNTolerantRegressor
    )


def test_unpickler_finds_the_legacy_class_references():
    """This is exactly the lookup joblib performs while restoring the probes."""
    install_legacy_aliases()
    unpickler = pickle.Unpickler(io.BytesIO(b""))

    assert unpickler.find_class("ampformer.probes.rf", "RFProbe") is RFProbe
    assert (
        unpickler.find_class("ampformer.probes._base", "_NaNTolerantRegressor")
        is _NaNTolerantRegressor
    )
