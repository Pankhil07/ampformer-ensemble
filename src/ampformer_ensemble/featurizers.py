"""Sequence featurizers backing the three random-forest ensemble members."""

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ampformer_ensemble._compat import install_umap_stub


class Featurizer(Protocol):
    def featurize(self, sequences: list[str]) -> np.ndarray: ...


def _require_dep(dep_name: str, exc: Exception) -> None:
    """Re-raise an import failure, keeping what actually went wrong.

    The dependency is often installed but at a version missing the symbol --
    seqme dropped Hyformer in 0.5.1 -- so the original message has to survive.
    """
    raise ImportError(
        f"Could not import {dep_name!r}: {exc}. Check that {dep_name} is "
        "installed at the version this package pins; `uv sync` does that."
    ) from exc


@dataclass
class ModlampPcatsGlobalFeaturizer:
    """modlamp pepCATS cross-correlation plus its global descriptor block."""

    window: int = 3
    ph: float = 7.4
    amide: bool = True

    def featurize(self, sequences: list[str]) -> np.ndarray:
        try:
            from modlamp.descriptors import GlobalDescriptor, PeptideDescriptor
        except Exception as exc:  # pragma: no cover
            _require_dep("modlamp", exc)

        seqs = [s.upper() for s in sequences]
        pc = PeptideDescriptor(seqs, "pepcats")
        pc.calculate_crosscorr(self.window)

        gd = GlobalDescriptor(seqs)
        gd.calculate_all(ph=self.ph, amide=self.amide)

        return np.hstack([pc.descriptor, gd.descriptor]).astype(np.float32, copy=False)


def _resolve_seqme_checkpoint(checkpoint_token: str, checkpoint_enum: Any) -> Any:
    try:
        return getattr(checkpoint_enum, checkpoint_token)
    except AttributeError as exc:
        raise ValueError(
            f"Unknown checkpoint token {checkpoint_token!r} "
            f"for {checkpoint_enum.__name__}."
        ) from exc


@dataclass
class _SeqmeEmbeddingFeaturizer:
    """Shared plumbing for the seqme-backed protein language models."""

    checkpoint: str
    batch_size: int = 64
    verbose: bool = False
    device: str | None = None
    offload_to_cpu_after_call: bool = True

    _model: Any | None = None

    def _build_model(self) -> Any:  # pragma: no cover - overridden
        raise NotImplementedError

    def _get_model(self) -> Any:
        if self._model is None:
            install_umap_stub()
            self._model = self._build_model()
        return self._model

    def featurize(self, sequences: list[str]) -> np.ndarray:
        model = self._get_model()
        try:
            X = model.embed(sequences)
        except Exception as exc:  # pragma: no cover - depends on GPU state
            if "out of memory" not in str(exc).lower():
                raise
            # Retry once on CPU rather than losing the batch.
            self.device = "cpu"
            self._model = None
            X = self._get_model().embed(sequences)

        X = np.asarray(X, dtype=np.float32)
        self._maybe_offload_and_clear(model)
        return X

    def _maybe_offload_and_clear(self, model: Any) -> None:
        if self.offload_to_cpu_after_call:
            with contextlib.suppress(Exception):
                model.model.to("cpu")
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


@dataclass
class ESM2Featurizer(_SeqmeEmbeddingFeaturizer):
    def _build_model(self) -> Any:
        try:
            from seqme.models import ESM2, ESM2Checkpoint
        except Exception as exc:  # pragma: no cover
            _require_dep("seqme", exc)
        return ESM2(
            _resolve_seqme_checkpoint(self.checkpoint, ESM2Checkpoint),
            batch_size=self.batch_size,
            verbose=self.verbose,
            device=self.device,
        )


@dataclass
class HyformerFeaturizer(_SeqmeEmbeddingFeaturizer):
    def _build_model(self) -> Any:
        try:
            from seqme.models import Hyformer, HyformerCheckpoint
        except Exception as exc:  # pragma: no cover
            _require_dep("seqme", exc)
        model = Hyformer(
            _resolve_seqme_checkpoint(self.checkpoint, HyformerCheckpoint),
            batch_size=self.batch_size,
            verbose=self.verbose,
            device=self.device,
        )

        # hyformer's DataLoader workers fail to pickle on some HPC setups;
        # keeping num_workers=0 avoids spawning them at all.
        with contextlib.suppress(Exception):
            from hyformer.utils.data.utils import create_dataloader

            model._create_dataloader_fn = functools.partial(
                create_dataloader, num_workers=0
            )

        return model


def build_featurizer(kind: str, params: dict[str, Any]) -> Featurizer:
    """Construct the featurizer named by a config entry's ``kind``."""
    if kind == "modlamp_pcats_global":
        return ModlampPcatsGlobalFeaturizer(
            window=int(params.get("window", 3)),
            ph=float(params.get("ph", 7.4)),
            amide=bool(params.get("amide", True)),
        )

    if kind in ("esm2", "hyformer"):
        checkpoint = params.get("checkpoint")
        if not checkpoint:
            raise ValueError(f"{kind} featurizer requires 'checkpoint'.")
        cls = ESM2Featurizer if kind == "esm2" else HyformerFeaturizer
        return cls(
            checkpoint=str(checkpoint),
            batch_size=int(params.get("batch_size", 64)),
            verbose=bool(params.get("verbose", False)),
            device=params.get("device"),
            offload_to_cpu_after_call=bool(
                params.get("offload_to_cpu_after_call", True)
            ),
        )

    raise ValueError(f"Unknown featurizer kind: {kind!r}")
