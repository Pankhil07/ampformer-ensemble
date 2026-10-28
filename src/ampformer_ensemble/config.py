"""Loading and validation of ``ensemble.json``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

AggregateMethod = Literal["mean", "mean_minus_lambda_std"]

#: The ensemble description shipped with the package.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "assets" / "ensemble.json"


@dataclass(frozen=True)
class AggregateSpec:
    method: AggregateMethod = "mean"
    lambda_: float = 0.0


@dataclass(frozen=True)
class FeaturizerSpec:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemberSpec:
    name: str
    probe_path: Path
    featurizer: FeaturizerSpec


@dataclass(frozen=True)
class EnsembleConfig:
    task: str
    aggregate: AggregateSpec
    members: list[MemberSpec]
    target_columns: list[str]

    @staticmethod
    def _require(obj: dict[str, Any], key: str) -> Any:
        if key not in obj:
            raise ValueError(f"Missing required config key: {key!r}")
        return obj[key]

    @classmethod
    def load(
        cls, path: str | Path | None = None, *, weights_dir: str | Path | None = None
    ) -> EnsembleConfig:
        """Read a config file.

        Relative ``probe_path`` entries resolve against *weights_dir* when given,
        otherwise against the config file's own directory.
        """
        path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        raw = json.loads(path.read_text())
        base = Path(weights_dir) if weights_dir is not None else path.parent
        return cls.from_dict(raw, base_dir=base)

    @classmethod
    def from_dict(
        cls, raw: dict[str, Any], *, base_dir: Path | None = None
    ) -> EnsembleConfig:
        if not isinstance(raw, dict):
            raise TypeError("Config must be a JSON object at top-level.")

        task = str(cls._require(raw, "task"))

        agg_raw = raw.get("aggregate", {"method": "mean"})
        if not isinstance(agg_raw, dict):
            raise TypeError("'aggregate' must be an object.")
        method = agg_raw.get("method", "mean")
        if method not in ("mean", "mean_minus_lambda_std"):
            raise ValueError(
                "Unsupported aggregate.method. "
                "Supported: 'mean', 'mean_minus_lambda_std'."
            )
        lambda_ = float(agg_raw.get("lambda", agg_raw.get("lambda_", 0.0)))
        aggregate = AggregateSpec(method=method, lambda_=lambda_)

        members_raw = cls._require(raw, "members")
        if not isinstance(members_raw, list) or not members_raw:
            raise ValueError("'members' must be a non-empty list.")

        members: list[MemberSpec] = []
        for i, m in enumerate(members_raw):
            if not isinstance(m, dict):
                raise TypeError(f"members[{i}] must be an object.")

            name = str(cls._require(m, "name"))
            probe_path = Path(str(cls._require(m, "probe_path")))
            if base_dir is not None and not probe_path.is_absolute():
                probe_path = base_dir / probe_path

            feat_raw = cls._require(m, "featurizer")
            if not isinstance(feat_raw, dict):
                raise TypeError(f"members[{i}].featurizer must be an object.")
            kind = str(cls._require(feat_raw, "kind"))
            params = {k: v for k, v in feat_raw.items() if k != "kind"}

            members.append(
                MemberSpec(
                    name=name,
                    probe_path=probe_path,
                    featurizer=FeaturizerSpec(kind=kind, params=params),
                )
            )

        names = [m.name for m in members]
        if len(set(names)) != len(names):
            raise ValueError("Member names must be unique.")

        targets = raw.get("target_columns")
        if not isinstance(targets, list) or not targets:
            raise ValueError("'target_columns' must be a non-empty list.")

        return EnsembleConfig(
            task=task,
            aggregate=aggregate,
            members=members,
            target_columns=[str(name) for name in targets],
        )
