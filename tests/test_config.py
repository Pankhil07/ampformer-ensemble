from pathlib import Path

from ampformer_ensemble import TARGETS
from ampformer_ensemble.config import DEFAULT_CONFIG_PATH, EnsembleConfig


def test_shipped_config_matches_targets():
    config = EnsembleConfig.load(weights_dir=Path("/nonexistent"))
    assert config.target_columns == TARGETS
    assert config.task == "regression"


def test_shipped_config_members():
    config = EnsembleConfig.load(weights_dir=Path("/weights"))
    assert [m.name for m in config.members] == ["pcats_rf", "esm2_rf", "hyformer_rf"]
    assert [m.featurizer.kind for m in config.members] == [
        "modlamp_pcats_global",
        "esm2",
        "hyformer",
    ]
    # Relative probe paths resolve against the weights directory, not the asset.
    assert config.members[0].probe_path == Path("/weights/pcats_rf.joblib")
    assert DEFAULT_CONFIG_PATH.exists()


def test_aggregate_is_mean_minus_half_std():
    config = EnsembleConfig.load(weights_dir=Path("/weights"))
    assert config.aggregate.method == "mean_minus_lambda_std"
    assert config.aggregate.lambda_ == 0.5
