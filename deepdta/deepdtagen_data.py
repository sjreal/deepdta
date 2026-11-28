"""Data utilities for the official DeepDTAGen affinity checkpoints."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

PROTEIN_VOCAB = "ABCDEFGHIKLMNOPQRSTUVWXYZ"
PROTEIN_TO_IDX = {aa: i + 1 for i, aa in enumerate(PROTEIN_VOCAB)}
MAX_PROTEIN_LEN = 1000


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]


def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set] + [x not in allowable_set]


def atom_features(atom: Chem.Atom) -> np.ndarray:
    implicit_valence = atom.GetValence(Chem.ValenceType.IMPLICIT)
    values = (
        one_of_k_encoding_unk(
            atom.GetSymbol(),
            ["C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb", "Unknown"],
        )
        + one_of_k_encoding(atom.GetDegree(), list(range(11)))
        + one_of_k_encoding_unk(atom.GetTotalNumHs(), list(range(11)))
        + one_of_k_encoding_unk(implicit_valence, list(range(11)))
        + one_of_k_encoding_unk(atom.GetFormalCharge(), [-1, -2, 1, 2, 0])
        + one_of_k_encoding_unk(
            atom.GetHybridization(),
            [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D, Chem.rdchem.HybridizationType.SP3D2],
        )
        + [atom.GetIsAromatic(), atom.IsInRing()]
    )
    feature = np.asarray(values, dtype=np.float32)
    return feature / feature.sum()


@dataclass(frozen=True)
class DrugGraph:
    x: torch.Tensor
    edge_index: torch.Tensor


def smile_to_graph(smiles: str) -> DrugGraph:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    features = [atom_features(atom) for atom in mol.GetAtoms()]
    edges: list[tuple[int, int]] = []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(begin, end), (end, begin)])
    x = torch.from_numpy(np.stack(features).astype(np.float32))
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    return DrugGraph(x=x, edge_index=edge_index)


def encode_protein(sequence: str) -> torch.Tensor:
    ids = [PROTEIN_TO_IDX[aa] for aa in sequence[:MAX_PROTEIN_LEN] if aa in PROTEIN_TO_IDX]
    ids += [0] * (MAX_PROTEIN_LEN - len(ids))
    return torch.tensor(ids, dtype=torch.long)


def load_pairs(csv_path: str | Path) -> list[dict]:
    with Path(csv_path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["affinity"] = float(row["affinity"])
    return rows


class DeepDTAGenPairDataset:
    """Cached unique graphs/proteins plus drug-target pair records."""

    def __init__(self, csv_path: str | Path) -> None:
        self.rows = load_pairs(csv_path)
        self.graphs: dict[str, DrugGraph] = {}
        self.proteins: dict[str, torch.Tensor] = {}
        for row in self.rows:
            smiles, sequence = row["compound_iso_smiles"], row["target_sequence"]
            if smiles not in self.graphs:
                self.graphs[smiles] = smile_to_graph(smiles)
            if sequence not in self.proteins:
                self.proteins[sequence] = encode_protein(sequence)

    def __len__(self) -> int:
        return len(self.rows)

    def batch(self, indices: list[int] | np.ndarray, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xs, edge_indices, batches, targets, labels = [], [], [], [], []
        offset = 0
        for graph_id, idx in enumerate(indices):
            row = self.rows[int(idx)]
            graph = self.graphs[row["compound_iso_smiles"]]
            num_nodes = graph.x.size(0)
            xs.append(graph.x)
            edge_indices.append(graph.edge_index + offset)
            batches.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
            targets.append(self.proteins[row["target_sequence"]])
            labels.append(row["affinity"])
            offset += num_nodes
        x = torch.cat(xs, dim=0).to(device)
        edge_index = torch.cat(edge_indices, dim=1).to(device)
        batch = torch.cat(batches, dim=0).to(device)
        target = torch.stack(targets).to(device)
        y = torch.tensor(labels, dtype=torch.float32).to(device)
        return x, edge_index, batch, target, y
