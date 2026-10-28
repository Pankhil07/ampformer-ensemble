"""Guards against dependency drift that only shows up at prediction time.

Both verification jobs failed four minutes in because seqme 0.5.1 had silently
dropped the Hyformer model. These checks catch that at test time instead.
"""

import pytest


def test_seqme_exposes_the_models_the_featurizers_import():
    seqme_models = pytest.importorskip("seqme.models")

    # seqme 0.5.1 removed Hyformer; the pin in pyproject.toml holds it at 0.5.0.
    assert hasattr(seqme_models, "Hyformer"), (
        "Installed seqme has no Hyformer -- the hyformer_rf member cannot be "
        "built. seqme must stay at 0.5.0."
    )
    assert hasattr(seqme_models, "HyformerCheckpoint")
    assert hasattr(seqme_models, "ESM2")
    assert hasattr(seqme_models, "ESM2Checkpoint")


def test_the_pinned_checkpoints_exist_in_the_enums():
    seqme_models = pytest.importorskip("seqme.models")

    assert hasattr(seqme_models.ESM2Checkpoint, "shukla_group_peptide_650M")
    assert hasattr(seqme_models.HyformerCheckpoint, "peptides_34M")


def test_sklearn_matches_the_version_the_probes_were_pickled_with():
    import sklearn

    major, minor = (int(p) for p in sklearn.__version__.split(".")[:2])
    assert (major, minor) == (1, 8), (
        f"The probes were pickled with scikit-learn 1.8; found "
        f"{sklearn.__version__}. Predictions are not guaranteed to match."
    )
