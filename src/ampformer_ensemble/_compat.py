"""Make pickles that name ``ampformer.probes.*`` load inside this package.

The released ``*.joblib`` probes were saved from the research codebase, where
these classes lived in a package called ``ampformer``. Rather than re-pickling
159 MB of forests, this registers alias modules under the old names that resolve
to the inference-only classes in :mod:`ampformer_ensemble.probes`.
"""

from __future__ import annotations

import sys
import types

from ampformer_ensemble import probes

_ALIAS_ROOT = "ampformer"


def install_legacy_aliases() -> None:
    """Register ``ampformer.probes.*`` in ``sys.modules``. Safe to call twice."""
    if f"{_ALIAS_ROOT}.probes.rf" in sys.modules:
        return

    if _ALIAS_ROOT in sys.modules:
        # A real `ampformer` (the research package) is installed alongside us;
        # its own classes will satisfy the pickles, so leave it alone.
        return

    root = types.ModuleType(_ALIAS_ROOT)
    root.__path__ = []  # mark as a package so submodule imports resolve

    probes_pkg = types.ModuleType(f"{_ALIAS_ROOT}.probes")
    probes_pkg.__path__ = []
    probes_pkg.RFProbe = probes.RFProbe
    probes_pkg.RidgeProbe = probes.RidgeProbe
    probes_pkg.KNNProbe = probes.KNNProbe

    base = types.ModuleType(f"{_ALIAS_ROOT}.probes._base")
    base.BaseProbe = probes.BaseProbe
    base._NaNTolerantRegressor = probes._NaNTolerantRegressor

    rf = types.ModuleType(f"{_ALIAS_ROOT}.probes.rf")
    rf.RFProbe = probes.RFProbe

    ridge = types.ModuleType(f"{_ALIAS_ROOT}.probes.ridge")
    ridge.RidgeProbe = probes.RidgeProbe

    knn = types.ModuleType(f"{_ALIAS_ROOT}.probes.knn")
    knn.KNNProbe = probes.KNNProbe

    root.probes = probes_pkg
    probes_pkg._base = base
    probes_pkg.rf = rf
    probes_pkg.ridge = ridge
    probes_pkg.knn = knn

    sys.modules.update(
        {
            _ALIAS_ROOT: root,
            f"{_ALIAS_ROOT}.probes": probes_pkg,
            f"{_ALIAS_ROOT}.probes._base": base,
            f"{_ALIAS_ROOT}.probes.rf": rf,
            f"{_ALIAS_ROOT}.probes.ridge": ridge,
            f"{_ALIAS_ROOT}.probes.knn": knn,
        }
    )


def install_umap_stub() -> None:
    """Stand in for ``umap`` so importing ``seqme`` cannot fail on it.

    seqme imports its projection utilities at package-import time. They are not
    used for inference, and the real umap fails to import on some HPC setups
    because of numba's cache locator.
    """
    if "umap" in sys.modules:
        return

    stub = types.ModuleType("umap")

    class _UnavailableUMAP:
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("UMAP is unavailable in this environment.")

    stub.UMAP = _UnavailableUMAP
    sys.modules["umap"] = stub
