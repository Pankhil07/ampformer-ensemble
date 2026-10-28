"""Thin wrapper around the unmodified APEX repository.

APEX ships as a script, not a package. Rather than executing its ``predict.py``,
this reuses its helper functions and serialized ensemble models directly, so the
clone under ``weights/apex`` stays byte-for-byte upstream.
"""

from __future__ import annotations

import ast
import contextlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

#: APEX's own checkpoints, cloned by `ampformer-ensemble fetch-weights`.
APEX_REPO_URL = "https://gitlab.com/machine-biology-group-public/apex.git"

#: APEX averages 5 repeats of each architecture in `best_key_list`.
_REPEAT_NUM = 5


def _parse_apex_columns(predict_py: Path) -> list[str]:
    """Extract the ``col = [...]`` list from APEX's predict.py without running it."""
    tree = ast.parse(predict_py.read_text(encoding="utf-8"), filename=str(predict_py))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "col":
                    return ast.literal_eval(node.value)
    raise RuntimeError(f"Could not find `col = [...]` in {predict_py}")


@contextlib.contextmanager
def _sys_path_prepend(path: Path):
    path_str = str(path)
    sys.path.insert(0, path_str)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(path_str)


@dataclass(frozen=True)
class ApexAssets:
    apex_dir: Path
    predict_py: Path
    best_key_list: Path
    aaindex_csv: Path
    trained_models_dir: Path

    @classmethod
    def resolve(cls, apex_dir: str | os.PathLike[str]) -> ApexAssets:
        base = Path(apex_dir).expanduser().resolve()
        assets = cls(
            apex_dir=base,
            predict_py=base / "predict.py",
            best_key_list=base / "best_key_list",
            aaindex_csv=base / "aaindex1.csv",
            trained_models_dir=base / "trained_models",
        )
        missing = [
            p
            for p in (assets.predict_py, assets.best_key_list, assets.aaindex_csv)
            if not p.exists()
        ]
        if missing or not assets.trained_models_dir.exists():
            raise FileNotFoundError(
                f"APEX assets not found at {base}. Run `ampformer-ensemble "
                "fetch-weights` to clone the APEX repository."
            )
        return assets


class ApexPredictor:
    """Run APEX's deep ensemble over peptide sequences."""

    def __init__(
        self,
        *,
        apex_dir: str | os.PathLike[str],
        device: str | None = None,
        batch_size: int = 1024,
        max_len: int = 52,
        transform: str = "raw",
    ) -> None:
        """
        Parameters
        ----------
        apex_dir:
            Path to the cloned APEX repository.
        device:
            Torch device string. ``None`` means CPU -- see :meth:`_resolve_device`.
        batch_size:
            Inference batch size.
        max_len:
            Maximum encoded peptide length (APEX uses 52, i.e. 50 residues).
        transform:
            ``"raw"`` returns the model's native pMIC-like output, which is what
            the ensemble stacks. ``"mic"`` applies APEX's ``10**(6 - y)`` to give
            MIC in uM.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_len <= 0:
            raise ValueError("max_len must be positive")
        if transform not in {"mic", "raw"}:
            raise ValueError("transform must be one of {'mic', 'raw'}")

        self.assets = ApexAssets.resolve(apex_dir)
        self.batch_size = int(batch_size)
        self.max_len = int(max_len)
        self.transform = transform

        with _sys_path_prepend(self.assets.apex_dir):
            from utils import AAindex, make_vocab, onehot_encoding

        self._apex_make_vocab = make_vocab
        self._apex_AAindex = AAindex
        self._apex_onehot = onehot_encoding

        self.columns = _parse_apex_columns(self.assets.predict_py)

        import torch

        self._torch = torch
        self.device = self._resolve_device(torch, device)
        self._load_vocab_and_models()

    @staticmethod
    def _resolve_device(torch, device: str | None):
        """Pick a device, defaulting to CPU.

        On some HPC systems ``torch.cuda.is_available()`` is True while the
        installed build does not support the resident GPU's compute capability,
        so CUDA is only used when asked for explicitly.
        """
        if device is None:
            return torch.device("cpu")
        return torch.device(device)

    def _load_vocab_and_models(self) -> None:
        word2idx, _ = self._apex_make_vocab()
        self._apex_AAindex(str(self.assets.aaindex_csv), word2idx)
        self.word2idx = word2idx

        model_list = [
            line.strip()
            for line in self.assets.best_key_list.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        models = []
        for a_model_name in model_list:
            for a_en in range(_REPEAT_NUM):
                key = f"trained_all_model_{a_model_name}_ensemble_{a_en}"
                model_path = self.assets.trained_models_dir / key
                if not model_path.exists():
                    raise FileNotFoundError(f"Missing APEX checkpoint: {model_path}")

                # The checkpoints are pickled nn.Module objects, so APEX's own
                # modules must be importable while they are unpickled.
                with _sys_path_prepend(self.assets.apex_dir):
                    model = self._torch.load(
                        model_path, map_location="cpu", weights_only=False
                    )
                models.append(model)

        if not models:
            raise RuntimeError("No APEX models loaded.")

        self.ensemble_num = len(models)
        self.models = [m.to(self.device).eval() for m in models]

    def predict(self, sequences: Iterable[str]) -> pd.DataFrame:
        """Predict for *sequences*, indexed by sequence with APEX's columns."""
        seq_list = [str(s).strip() for s in sequences]
        if not seq_list:
            raise ValueError("No sequences provided.")
        seq_arr = np.asarray(seq_list)

        amp_sum = None
        for model in self.models:
            preds = []
            n_batches = int(np.ceil(len(seq_arr) / float(self.batch_size)))
            for i in range(n_batches):
                seq_batch = seq_arr[i * self.batch_size : (i + 1) * self.batch_size]
                seq_rep, _, _ = self._apex_onehot(seq_batch, self.max_len, self.word2idx)
                x_seq = self._torch.as_tensor(
                    seq_rep, dtype=self._torch.long, device=self.device
                )
                with self._torch.inference_mode():
                    preds.append(model(x_seq).detach().to("cpu").numpy())

            amp_pred = np.vstack(preds) if len(preds) > 1 else preds[0]
            if self.transform == "mic":
                amp_pred = 10 ** (6 - amp_pred)

            amp_sum = amp_pred if amp_sum is None else amp_sum + amp_pred

        return pd.DataFrame(
            data=amp_sum / float(self.ensemble_num),
            columns=self.columns,
            index=seq_arr,
        )
