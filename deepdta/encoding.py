"""Character-level tokenizers for proteins and SMILES.

DeepDTA feeds the raw protein sequence and SMILES string through an
Embedding layer, so both are encoded as integer token sequences. Token ``0``
is reserved for padding. Vocabulary sizes are exposed so the model can be
constructed with the correct ``input_dim`` values.
"""

from __future__ import annotations

import torch

# 20 standard amino acids (single-letter codes), fixed order.
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_PROTEIN_TO_IDX = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}
PROTEIN_VOCAB_SIZE = len(AMINO_ACIDS) + 1  # 21 (0 = padding)

# Fixed SMILES alphabet (character-level), in the style used by DeepDTA.
# ``\\`` is a single literal backslash character.
SMILES_ALPHABET = "#%()+-./0123456789=@ABCDEFGHIKLMNOPRSTVXYZ\\[]abcdeghilnorst"
_SMILES_TO_IDX = {c: i + 2 for i, c in enumerate(SMILES_ALPHABET)}  # 0 pad, 1 unk
SMILES_VOCAB_SIZE = len(SMILES_ALPHABET) + 2  # pad + unk + alphabet


def protein_tokens(sequences: list[str], max_len: int) -> torch.Tensor:
    """Encode protein sequences to a padded Long tensor of shape (N, max_len)."""
    rows = []
    for seq in sequences:
        ids = [_PROTEIN_TO_IDX.get(aa, 0) for aa in seq[:max_len]]
        ids += [0] * (max_len - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)


def smiles_tokens(smiles_list: list[str], max_len: int) -> torch.Tensor:
    """Encode SMILES strings to a padded Long tensor of shape (N, max_len)."""
    rows = []
    for smi in smiles_list:
        ids = [_SMILES_TO_IDX.get(c, 1) for c in smi[:max_len]]  # 1 = unknown
        ids += [0] * (max_len - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long)
