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
_DEFAULT_KWARGS: dict | None = None


def get_predictor(**kwargs) -> EnsembleMIC:
    """Return the process-wide default predictor, building it on first call.

    Keyword arguments configure it -- ``device="cuda", apex_device="cuda"`` to
    use a GPU, or a different weights directory. Asking for a configuration
    that differs from the current one rebuilds the predictor, which reloads
    every member and takes a while; asking for the same one again returns the
    predictor already built, so calling this in a loop is cheap.
    """
    global _DEFAULT, _DEFAULT_KWARGS
    if _DEFAULT is None or (kwargs and kwargs != _DEFAULT_KWARGS):
        _DEFAULT = EnsembleMIC(**kwargs)
        _DEFAULT_KWARGS = kwargs
    return _DEFAULT


def predict(
    sequences: Sequence[str],
    *,
    active_threshold_um: float = ACTIVE_MIC_THRESHOLD_UM,
    **predictor_kwargs,
) -> pd.DataFrame:
    """Predict MICs for *sequences* using the default predictor.

    Returns one row per sequence: the sequence and its length, the geometric
    mean MIC in uM across all 11 strains, how many of those strains are
    predicted below 32 uM, and the per-strain MIC in uM.

    Keyword arguments other than *active_threshold_um* configure the
    predictor, so ``predict(seqs, device="cuda", apex_device="cuda")`` runs on
    a GPU. Doing that rebuilds the process-wide predictor, which means
    reloading the members, so for repeated calls build an :class:`EnsembleMIC`
    once and keep it instead.
    """
    return get_predictor(**predictor_kwargs).predict(
        sequences, active_threshold_um=active_threshold_um
    )


def predict_matrix(
    sequences: Sequence[str], **predictor_kwargs
) -> np.ndarray:
    """Predict MICs as a plain ``(len(sequences), 11)`` array of uM values.

    Columns follow :data:`TARGETS`. Keyword arguments configure the predictor,
    as in :func:`predict`.
    """
    return get_predictor(**predictor_kwargs).predict_matrix(sequences)
