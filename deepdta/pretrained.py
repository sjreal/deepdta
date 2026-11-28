"""Pretrained DeepDTA-family model from DeepPurpose (``CNN_CNN_DAVIS``).

This wraps the public checkpoint 'model_DeepDTA_DAVIS' published by DeepPurpose
(https://github.com/kexinhuang12345/DeepPurpose), downloadable from Harvard
Dataverse (file id 4159673).

It is **not** the original DeepDTA architecture: DeepPurpose uses its own CNN
variant with one-hot character inputs and different kernel sizes, so these
weights cannot be loaded into :mod:`deepdta.model`. See the README for a full
comparison.

Example:
    >>> from deepdta.pretrained import DeepDTAPredictor
    >>> model = DeepDTAPredictor()
    >>> model.predict("CC1=C(C(=CC=C1)Cl)NC(=O)C2=CN=C(S2)...", "PFWKILNPLLERGT...")
    10.4
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "DeepDTAPredictor",
    "DBTA",
    "CNNEncoder",
    "encode_drug",
    "encode_protein",
    "DEFAULT_CHECKPOINT",
]

DEFAULT_CHECKPOINT = Path("pretrained/model_DeepDTA_DAVIS/model.pt")

# --- Vocabularies, verbatim from DeepPurpose/utils.py --------------------- #
AMINO_CHAR = [
    "?", "A", "C", "B", "E", "D", "G", "F", "I", "H", "K", "M", "L", "O",
    "N", "Q", "P", "S", "R", "U", "T", "W", "V", "Y", "X", "Z",
]
SMILES_CHAR = [
    "?", "#", "%", ")", "(", "+", "-", ".", "1", "0", "3", "2", "5", "4",
    "7", "6", "9", "8", "=", "A", "C", "B", "E", "D", "G", "F", "I",
    "H", "K", "M", "L", "O", "N", "P", "S", "R", "U", "T", "W", "V",
    "Y", "[", "Z", "]", "_", "a", "c", "b", "e", "d", "g", "f", "i",
    "h", "m", "l", "o", "n", "s", "r", "u", "t", "y",
]

# sklearn's OneHotEncoder sorts categories, so one-hot columns are sorted too.
_AMINO_SORTED = sorted(AMINO_CHAR)
_SMILES_SORTED = sorted(SMILES_CHAR)
_AMINO_IDX = {c: i for i, c in enumerate(_AMINO_SORTED)}
_SMILES_IDX = {c: i for i, c in enumerate(_SMILES_SORTED)}

MAX_SEQ_PROTEIN = 1000
MAX_SEQ_DRUG = 100


def encode_protein(seq: str) -> np.ndarray:
    """One-hot encode a protein sequence to shape (26, 1000)."""
    chars = [c if c in _AMINO_IDX else "?" for c in seq.upper()[:MAX_SEQ_PROTEIN]]
    chars += ["?"] * (MAX_SEQ_PROTEIN - len(chars))
    out = np.zeros((len(_AMINO_SORTED), MAX_SEQ_PROTEIN), dtype=np.float32)
    out[[_AMINO_IDX[c] for c in chars], np.arange(MAX_SEQ_PROTEIN)] = 1.0
    return out


def encode_drug(smiles: str) -> np.ndarray:
    """One-hot encode a SMILES string to shape (63, 100)."""
    chars = [c if c in _SMILES_IDX else "?" for c in smiles[:MAX_SEQ_DRUG]]
    chars += ["?"] * (MAX_SEQ_DRUG - len(chars))
    out = np.zeros((len(_SMILES_SORTED), MAX_SEQ_DRUG), dtype=np.float32)
    out[[_SMILES_IDX[c] for c in chars], np.arange(MAX_SEQ_DRUG)] = 1.0
    return out


# --- Model, mirroring DeepPurpose/encoders.py + DTI.py -------------------- #
class CNNEncoder(nn.Module):
    """DeepPurpose's CNN branch: 3 conv layers -> global max pool -> Linear."""

    def __init__(self, in_ch: list[int], kernels: list[int], hidden_dim: int, conv_dtype):
        super().__init__()
        self.conv_dtype = conv_dtype
        self.conv = nn.ModuleList(
            [nn.Conv1d(in_ch[i], in_ch[i + 1], kernels[i]) for i in range(len(kernels))]
        ).to(conv_dtype)
        self.fc1 = nn.Linear(in_ch[-1], hidden_dim)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        x = v.to(self.conv_dtype)
        for layer in self.conv:
            x = F.relu(layer(x))
        x = F.adaptive_max_pool1d(x, output_size=1)
        return self.fc1(x.view(x.size(0), -1).float())


class DBTA(nn.Module):
    """DeepPurpose's Drug-Target Binding Affinity model."""

    def __init__(self, conv_dtype=torch.float32, drop_out: float = 0.1):
        super().__init__()
        self.model_drug = CNNEncoder([63, 32, 64, 96], [4, 6, 8], 256, conv_dtype)
        self.model_protein = CNNEncoder([26, 32, 64, 96], [4, 8, 12], 256, conv_dtype)
        dims = [512, 1024, 1024, 512, 1]
        self.dropout = nn.Dropout(drop_out)
        self.predictor = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )

    def forward(self, v_D: torch.Tensor, v_P: torch.Tensor) -> torch.Tensor:
        v_f = torch.cat((self.model_drug(v_D), self.model_protein(v_P)), 1)
        for i, layer in enumerate(self.predictor):
            if i == len(self.predictor) - 1:
                v_f = layer(v_f)
            else:
                v_f = F.relu(self.dropout(layer(v_f)))
        return v_f


class DeepDTAPredictor:
    """Score drug-target pairs with the pretrained DeepPurpose CNN_CNN_DAVIS model.

    Predictions are on the pKd scale: ``pKd = 9 - log10(Kd_in_nM)``.
    Higher means stronger predicted binding.
    """

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        device: str | None = None,
        batch_size: int = 64,
    ) -> None:
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.batch_size = batch_size

        # MPS has no float64 support; DeepPurpose's conv layers are float64.
        conv_dtype = torch.float64 if self.device.type == "cpu" else torch.float32
        self.model = DBTA(conv_dtype)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)

    @torch.no_grad()
    def predict_batch(self, smiles_list: list[str], sequences: list[str]) -> np.ndarray:
        """Score paired lists of SMILES and protein sequences -> (N,) pKd array."""
        if len(smiles_list) != len(sequences):
            raise ValueError("smiles_list and sequences must have the same length")

        preds: list[np.ndarray] = []
        for start in range(0, len(smiles_list), self.batch_size):
            sl = slice(start, start + self.batch_size)
            d = np.stack([encode_drug(s) for s in smiles_list[sl]])
            p = np.stack([encode_protein(s) for s in sequences[sl]])
            out = self.model(
                torch.from_numpy(d).to(self.device),
                torch.from_numpy(p).to(self.device),
            )
            preds.append(out.squeeze(1).cpu().numpy())
        return np.concatenate(preds) if preds else np.empty(0)

    def predict(self, smiles: str, sequence: str) -> float:
        """Score a single drug-target pair, returning pKd."""
        return float(self.predict_batch([smiles], [sequence])[0])


def pKd_to_nM(pkd: float) -> float:
    """Convert a pKd value back to Kd in nanomolar."""
    return float(10.0 ** (9.0 - pkd))
