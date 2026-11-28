"""PyTorch implementation of DeepDTA (Öztürk et al., 2018).

This is a line-by-line port of the original ``build_combined_categorical``
model (TensorFlow 1.x / Keras 2.x). The architecture is unchanged:

  protein  -> Embedding -> Conv1D(32) -> Conv1D(64) -> Conv1D(96) -> GlobalMaxPool
  smiles   -> Embedding -> Conv1D(32) -> Conv1D(64) -> Conv1D(96) -> GlobalMaxPool
  concat(96 + 96) -> Dense(1024) -> Dense(1024) -> Dense(512) -> Dense(1)

Differences from the original are cosmetic and limited to what Keras and
PyTorch do differently:
  * Keras ``Conv1D(padding='valid')`` == PyTorch ``Conv1d(padding=0)``.
  * Keras ``GlobalMaxPooling1D`` == ``tensor.max(dim=2).values``.
  * The original has no masking/padding_idx, so neither does this port.
"""

from __future__ import annotations

import torch
from torch import nn


class DeepDTA(nn.Module):
    """Drug-target binding affinity regression model.

    Args:
        protein_vocab_size: Number of amino-acid tokens (0 = padding).
        smiles_vocab_size: Number of SMILES character tokens (0 = padding).
        embed_dim: Embedding dimension (128 in the paper).
        num_filters: Base filter count. Layers use 1x/2x/3x of this (32/64/96).
        protein_kernel_size: Conv1D kernel for the protein branch (8 or 12).
        smiles_kernel_size: Conv1D kernel for the SMILES branch (4 or 8).
        fc_hidden: Hidden sizes of the three dense layers.
        dropout: Dropout probability after the first two dense layers.
    """

    def __init__(
        self,
        protein_vocab_size: int = 21,
        smiles_vocab_size: int = 65,
        embed_dim: int = 128,
        num_filters: int = 32,
        protein_kernel_size: int = 8,
        smiles_kernel_size: int = 4,
        fc_hidden: tuple[int, int, int] = (1024, 1024, 512),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # --- Protein (target) branch -------------------------------------
        self.protein_embedding = nn.Embedding(protein_vocab_size, embed_dim)
        self.protein_cnn = nn.Sequential(
            nn.Conv1d(embed_dim, num_filters, protein_kernel_size),
            nn.ReLU(),
            nn.Conv1d(num_filters, num_filters * 2, protein_kernel_size),
            nn.ReLU(),
            nn.Conv1d(num_filters * 2, num_filters * 3, protein_kernel_size),
            nn.ReLU(),
        )

        # --- Drug (SMILES) branch ----------------------------------------
        self.smiles_embedding = nn.Embedding(smiles_vocab_size, embed_dim)
        self.smiles_cnn = nn.Sequential(
            nn.Conv1d(embed_dim, num_filters, smiles_kernel_size),
            nn.ReLU(),
            nn.Conv1d(num_filters, num_filters * 2, smiles_kernel_size),
            nn.ReLU(),
            nn.Conv1d(num_filters * 2, num_filters * 3, smiles_kernel_size),
            nn.ReLU(),
        )

        # --- Combined fully-connected head -------------------------------
        concat_dim = num_filters * 3 * 2  # 96 protein + 96 smiles
        self.fc = nn.Sequential(
            nn.Linear(concat_dim, fc_hidden[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden[0], fc_hidden[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden[1], fc_hidden[2]),
            nn.ReLU(),
            nn.Linear(fc_hidden[2], 1),
        )

    def forward(self, protein: torch.Tensor, smiles: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            protein: Long tensor of shape (batch, max_seq_len).
            smiles: Long tensor of shape (batch, max_smi_len).

        Returns:
            Predicted affinity of shape (batch, 1).
        """
        # Protein branch: (B, L_p) -> (B, L_p, E) -> (B, E, L_p) -> (B, 96)
        p = self.protein_embedding(protein)
        p = p.permute(0, 2, 1)
        p = self.protein_cnn(p)
        p = p.max(dim=2).values  # global max pool

        # SMILES branch: (B, L_s) -> (B, L_s, E) -> (B, E, L_s) -> (B, 96)
        s = self.smiles_embedding(smiles)
        s = s.permute(0, 2, 1)
        s = self.smiles_cnn(s)
        s = s.max(dim=2).values

        x = torch.cat([s, p], dim=1)  # (B, 192)
        return self.fc(x)  # (B, 1)
