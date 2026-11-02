"""The ensemble itself: three random-forest members plus APEX."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ampformer_ensemble._compat import install_legacy_aliases
from ampformer_ensemble.config import EnsembleConfig
from ampformer_ensemble.featurizers import Featurizer, build_featurizer
from ampformer_ensemble.probes import BaseProbe
from ampformer_ensemble.targets import (
    ACTIVE_MIC_THRESHOLD_UM,
    APEX_MAX_RESIDUES,
    MIN_RESIDUES,
    STANDARD_AA,
    canonical_target_name,
)
from ampformer_ensemble.weights import default_weights_dir, ensure_apex, ensure_probes


@dataclass(frozen=True)
class _Member:
    name: str
    featurizer: Featurizer
    probe: BaseProbe


def pmic_to_mic_um(pmic: np.ndarray) -> np.ndarray:
    """Convert pMIC (= -log10 MIC in M) to MIC in micromolar."""
    return 10.0 ** (6.0 - np.asarray(pmic, dtype=np.float64))


def validate_sequences(sequences: Sequence[str]) -> list[str]:
    """Upper-case and check *sequences*, raising on anything unpredictable."""
    seqs = [str(s).strip().upper() for s in sequences]

    bad_alphabet = [s for s in seqs if set(s) - STANDARD_AA]
    too_short = [s for s in seqs if len(s) < MIN_RESIDUES]
    if bad_alphabet:
        raise ValueError(
            f"{len(bad_alphabet)} sequence(s) contain non-standard residues, "
            f"e.g. {bad_alphabet[0]!r}. Only the 20 standard amino acids are "
            "supported."
        )
    if too_short:
        raise ValueError(
            f"{len(too_short)} sequence(s) are shorter than {MIN_RESIDUES} "
            f"residues, e.g. {too_short[0]!r}. The pepCATS cross-correlation "
            "needs at least that many."
        )

    truncated = [s for s in seqs if len(s) > APEX_MAX_RESIDUES]
    if truncated:
        warnings.warn(
            f"{len(truncated)} sequence(s) are longer than {APEX_MAX_RESIDUES} "
            "residues and will be truncated by APEX's encoder; their predictions "
            "reflect only the first "
            f"{APEX_MAX_RESIDUES} residues for that member.",
            stacklevel=3,
        )
    return seqs


class EnsembleMIC:
    """Predicts MIC against 11 pathogens for peptide sequences.

    Members are the three saved random forests (pepCATS descriptors, ESM2
    embeddings, Hyformer embeddings) and APEX, aggregated on the pMIC scale as
    ``mean - lambda * std`` so that member disagreement penalises a peptide.

    Models are loaded on first use, not in ``__init__``.
    """

    def __init__(
        self,
        *,
        weights_dir: str | Path | None = None,
        config_path: str | Path | None = None,
        device: str | None = None,
        batch_size: int = 256,
        apex_device: str | None = None,
        apex_batch_size: int = 1024,
        chunk_size: int = 5000,
        include_apex: bool = True,
        include_probes: bool = True,
        auto_fetch: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        weights_dir:
            Directory holding the probe ``.joblib`` files and the ``apex``
            clone. Defaults to ``$AMPFORMER_ENSEMBLE_WEIGHTS``, else
            ``./weights`` when it exists, else
            ``~/.cache/ampformer-ensemble/weights``.
        device, batch_size:
            Torch device and batch size for the ESM2 and Hyformer featurizers.
            ``device=None`` lets seqme choose.
        apex_device, apex_batch_size:
            The same for APEX. ``apex_device=None`` means CPU.
        chunk_size:
            Sequences featurized per pass; bounds peak memory on large inputs.
        include_apex, include_probes:
            Switch member groups off to reproduce an APEX-only or
            random-forest-only run. The target set and scale stay the same.
        auto_fetch:
            Download whatever weights are missing on first use. Set it to
            False to fail with a message instead, which is what you want on a
            compute node with no outbound network.
        """
        if not (include_apex or include_probes):
            raise ValueError("At least one of include_apex/include_probes must be set.")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        self.weights_dir = Path(weights_dir or default_weights_dir())
        self.config = EnsembleConfig.load(config_path, weights_dir=self.weights_dir)
        self.device = device
        self.batch_size = int(batch_size)
        self.apex_device = apex_device
        self.apex_batch_size = int(apex_batch_size)
        self.chunk_size = int(chunk_size)
        self.include_apex = include_apex
        self.include_probes = include_probes
        self.auto_fetch = auto_fetch

        self._members: list[_Member] | None = None
        self._apex: Any | None = None
        self._warned_about_device = False

    @property
    def targets(self) -> list[str]:
        """The pathogen strains predicted, in column order."""
        return list(self.config.target_columns)

    @property
    def member_names(self) -> list[str]:
        names = [m.name for m in self.config.members] if self.include_probes else []
        return names + (["apex"] if self.include_apex else [])

    # ---- loading ---------------------------------------------------------

    def _warn_if_gpu_idle(self) -> None:
        """Warn once if this will run on CPU although a GPU is present.

        Neither default means "pick the fast thing": the shipped config pins
        the featurizers to CPU, and ``apex_device=None`` is CPU outright. On a
        GPU node that is a silent order-of-magnitude slowdown, so say so.
        """
        if self._warned_about_device:
            return
        self._warned_about_device = True

        on_cpu = []
        if self.include_probes and self.device is None:
            on_cpu.append("the featurizers (device=)")
        if self.include_apex and self.apex_device is None:
            on_cpu.append("APEX (apex_device=)")
        if not on_cpu:
            return

        try:
            import torch

            if not torch.cuda.is_available():
                return
        except Exception:  # pragma: no cover - torch always present in practice
            return

        warnings.warn(
            f"CUDA is available but {' and '.join(on_cpu)} will run on CPU. "
            'Pass device="cuda", apex_device="cuda" for a large speed-up. '
            "The defaults stay on CPU so results do not silently change with "
            "the hardware they are produced on.",
            stacklevel=3,
        )

    def _load_members(self) -> list[_Member]:
        if self._members is not None:
            return self._members

        self._warn_if_gpu_idle()
        install_legacy_aliases()
        if self.auto_fetch and any(
            not spec.probe_path.exists() for spec in self.config.members
        ):
            ensure_probes(self.weights_dir)

        members: list[_Member] = []
        for spec in self.config.members:
            if not spec.probe_path.exists():
                raise FileNotFoundError(
                    f"Missing probe weights: {spec.probe_path}. Run "
                    "`ampformer-ensemble fetch-weights` first."
                )
            featurizer = build_featurizer(spec.featurizer.kind, spec.featurizer.params)
            # The saved config pins the neural featurizers to CPU; this call's
            # settings win. seqme only moves a model onto its device in the
            # constructor, so keep models resident across chunks or CUDA tokens
            # would meet CPU weights on the second pass.
            if self.device is not None and hasattr(featurizer, "device"):
                featurizer.device = self.device
            if hasattr(featurizer, "batch_size"):
                featurizer.batch_size = self.batch_size
            if hasattr(featurizer, "offload_to_cpu_after_call"):
                featurizer.offload_to_cpu_after_call = False

            members.append(
                _Member(
                    name=spec.name,
                    featurizer=featurizer,
                    probe=BaseProbe.load(spec.probe_path),
                )
            )

        self._members = members
        return members

    def _load_apex(self) -> Any:
        if self._apex is None:
            self._warn_if_gpu_idle()
            from ampformer_ensemble.apex import ApexPredictor

            if self.auto_fetch:
                ensure_apex(self.weights_dir)

            self._apex = ApexPredictor(
                apex_dir=self.weights_dir / "apex",
                device=self.apex_device,
                batch_size=self.apex_batch_size,
                transform="raw",
            )
        return self._apex

    def load(self) -> EnsembleMIC:
        """Load every member up front instead of on first prediction."""
        if self.include_probes:
            self._load_members()
        if self.include_apex:
            self._load_apex()
        return self

    # ---- prediction ------------------------------------------------------

    def _align_apex_columns(self, frame: pd.DataFrame) -> np.ndarray:
        columns = {str(c): i for i, c in enumerate(frame.columns)}
        indices = []
        missing = []
        for name in self.config.target_columns:
            key = canonical_target_name(name)
            if key not in columns:
                missing.append(name)
            else:
                indices.append(columns[key])
        if missing:
            raise ValueError(f"APEX is missing target prediction columns: {missing}")
        return frame.to_numpy(dtype=np.float64)[:, indices]

    def _aggregate(self, member_preds: list[np.ndarray]) -> np.ndarray:
        if not member_preds:
            raise ValueError("No ensemble members produced predictions.")
        stacked = np.stack(member_preds, axis=0)
        method = self.config.aggregate.method
        if method == "mean":
            return stacked.mean(axis=0)
        if method == "mean_minus_lambda_std":
            lambda_ = self.config.aggregate.lambda_
            return stacked.mean(axis=0) - lambda_ * stacked.std(axis=0, ddof=0)
        raise ValueError(f"Unsupported aggregation method: {method!r}")

    def _predict_chunk(self, chunk: list[str]) -> np.ndarray:
        member_preds: list[np.ndarray] = []

        if self.include_probes:
            for member in self._load_members():
                X = member.featurizer.featurize(chunk)
                member_preds.append(
                    np.asarray(member.probe.predict(X), dtype=np.float64)
                )
                # Free the GPU between members; the models are large.
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

        if self.include_apex:
            apex = self._load_apex()
            frame = apex.predict(chunk)
            if [str(s).strip() for s in frame.index.tolist()] != chunk:
                raise ValueError("APEX returned predictions in a different order.")
            member_preds.append(self._align_apex_columns(frame))

        return self._aggregate(member_preds)

    def predict_pmic(self, sequences: Sequence[str]) -> np.ndarray:
        """Aggregated pMIC, shape ``(len(sequences), 11)``.

        Duplicate sequences are predicted once and the result broadcast back,
        so the returned rows line up with *sequences* as given.
        """
        seqs = validate_sequences(sequences)
        n_targets = len(self.config.target_columns)
        if not seqs:
            return np.empty((0, n_targets), dtype=np.float64)

        unique = list(dict.fromkeys(seqs))
        blocks = [
            self._predict_chunk(unique[start : start + self.chunk_size])
            for start in range(0, len(unique), self.chunk_size)
        ]
        pmic = np.vstack(blocks)

        position = {seq: i for i, seq in enumerate(unique)}
        return pmic[[position[s] for s in seqs]]

    def predict_matrix(self, sequences: Sequence[str]) -> np.ndarray:
        """MIC in uM, shape ``(len(sequences), 11)``, in :attr:`targets` order."""
        return pmic_to_mic_um(self.predict_pmic(sequences))

    def predict(
        self,
        sequences: Sequence[str],
        *,
        active_threshold_um: float = ACTIVE_MIC_THRESHOLD_UM,
    ) -> pd.DataFrame:
        """Predict MICs and summarise them, one row per input sequence.

        Columns are the sequence, its geometric-mean MIC across the 11 strains,
        how many of those strains fall below *active_threshold_um*, and then the
        per-strain MIC in uM.
        """
        seqs = validate_sequences(sequences)
        pmic = self.predict_pmic(seqs)
        mic_um = pmic_to_mic_um(pmic)

        frame = pd.DataFrame(
            {
                "sequence": seqs,
                "length": [len(s) for s in seqs],
                # The geometric mean over targets is 10 ** (6 - mean pMIC).
                "geomean_mic_uM": pmic_to_mic_um(pmic.mean(axis=1)),
                "n_active_strains": (mic_um < active_threshold_um).sum(axis=1),
                "n_strains": len(self.config.target_columns),
            }
        )
        for i, name in enumerate(self.config.target_columns):
            frame[f"{name} (uM)"] = mic_um[:, i]

        frame.attrs["active_threshold_uM"] = float(active_threshold_um)
        frame.attrs["members"] = self.member_names
        return frame
