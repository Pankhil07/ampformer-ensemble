"""Minimal, inference-only versions of the probe classes the weights were saved with.

The shipped ``*.joblib`` files were written by the research codebase, whose
pickles name ``ampformer.probes._base`` and ``ampformer.probes.rf``. Only the
classes reachable from those pickles are reproduced here -- enough to restore a
fitted probe and call :meth:`predict`. Training lives in the research repo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin, clone


class _NaNTolerantRegressor(RegressorMixin, BaseEstimator):
    """Wrapper that drops NaN-target rows before fitting the inner estimator.

    Instances of this class are embedded in the pickled
    :class:`~sklearn.multioutput.MultiOutputRegressor`, so the class must stay
    importable under its original name for the weights to load.
    """

    def __init__(self, estimator: BaseEstimator | None = None) -> None:
        self.estimator = estimator

    def fit(self, X, y, **fit_params):
        valid = np.isfinite(y)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X[valid], y[valid], **fit_params)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


class BaseProbe:
    """Restores a probe saved by the research codebase and predicts with it."""

    task_type: str
    model_: BaseEstimator | None

    def predict(self, X: ArrayLike) -> np.ndarray:
        if getattr(self, "model_", None) is None:
            raise RuntimeError("Probe has no fitted model.")
        return self.model_.predict(np.asarray(X, dtype=np.float32))

    @classmethod
    def load(cls, path: str | Path) -> BaseProbe:
        """Load a probe written by ``BaseProbe.save``.

        The saved state names its own class, so the concrete probe type comes
        from the file rather than from the class this is called on.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No saved probe found at {path}")
        state: dict[str, Any] = joblib.load(path)
        probe_cls = state["cls"]
        probe = probe_cls.__new__(probe_cls)
        probe.task_type = state["task_type"]
        probe.random_state = state["random_state"]
        probe.n_jobs = state["n_jobs"]
        probe.cv_folds = state["cv_folds"]
        probe.verbose = state.get("verbose", 0)
        probe.estimator_params = state.get("estimator_params", {})
        probe.model_ = state["model_"]
        probe.cv_results_ = state["cv_results_"]
        return probe


class RFProbe(BaseProbe):
    """Random Forest probe."""


class RidgeProbe(BaseProbe):
    """Ridge regression probe."""


class KNNProbe(BaseProbe):
    """k-nearest-neighbours probe."""
