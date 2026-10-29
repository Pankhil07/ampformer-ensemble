"""Ensemble MIC prediction for antimicrobial peptides.

    >>> from ampformer_ensemble import predict
    >>> predict(["GIGKFLHSAKKFGKAFVGEIMNS"])

The ensemble combines three random-forest probes (pepCATS descriptors, ESM2
embeddings, Hyformer embeddings) with APEX, aggregating on the pMIC scale as
``mean - 0.5 * std`` across members.

The first call downloads whatever weights are missing; pass
``auto_fetch=False`` to :class:`EnsembleMIC` to turn that off.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ampformer_ensemble.config import EnsembleConfig
from ampformer_ensemble.predictor import EnsembleMIC, pmic_to_mic_um
from ampformer_ensemble.targets import (
    ACTIVE_MIC_THRESHOLD_UM,
    GRAM_NEGATIVE_TARGETS,
    GRAM_POSITIVE_TARGETS,
    TARGETS,
)
from ampformer_ensemble.weights import (
    default_probes_hf_repo,
    default_weights_dir,
    ensure_apex,
    ensure_probes,
)

__version__ = "0.1.0"

__all__ = [
    "ACTIVE_MIC_THRESHOLD_UM",
    "EnsembleConfig",
    "EnsembleMIC",
    "GRAM_NEGATIVE_TARGETS",
    "GRAM_POSITIVE_TARGETS",
    "TARGETS",
    "default_probes_hf_repo",
    "default_weights_dir",
    "ensure_apex",
    "ensure_probes",
    "get_predictor",
    "pmic_to_mic_um",
    "predict",
    "predict_matrix",
]

_DEFAULT: EnsembleMIC | None = None


def get_predictor(**kwargs) -> EnsembleMIC:
    """Return the process-wide default predictor, building it on first call.

    Any keyword argument rebuilds it with that configuration -- useful for
    pointing at a GPU (``device="cuda", apex_device="cuda"``) or a different
    weights directory. Loading the members takes a while, so hold on to the
    returned object rather than calling this in a loop.
    """
    global _DEFAULT
    if kwargs:
        _DEFAULT = EnsembleMIC(**kwargs)
    elif _DEFAULT is None:
        _DEFAULT = EnsembleMIC()
    return _DEFAULT


def predict(sequences: Sequence[str], **kwargs) -> pd.DataFrame:
    """Predict MICs for *sequences* using the default predictor.

    Returns one row per sequence: the sequence and its length, the geometric
    mean MIC in uM across all 11 strains, how many of those strains are
    predicted below 32 uM, and the per-strain MIC in uM.
    """
    return get_predictor().predict(sequences, **kwargs)


def predict_matrix(sequences: Sequence[str]) -> np.ndarray:
    """Predict MICs as a plain ``(len(sequences), 11)`` array of uM values.

    Columns follow :data:`TARGETS`.
    """
    return get_predictor().predict_matrix(sequences)
