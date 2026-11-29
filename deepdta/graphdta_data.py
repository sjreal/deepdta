"""GraphDTA molecular features and Davis/KIBA pair datasets."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from deepdta.deepdtagen_data import encode_protein

ATOM_SYMBOLS = ["C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb", "Unknown"]


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == value for value in allowable_set]


def atom_features(atom: Chem.Atom) -> np.ndarray:
    implicit_valence = atom.GetValence(Chem.ValenceType.IMPLICIT)
    values = (
        one_of_k_encoding(atom.GetSymbol(), ATOM_SYMBOLS)
        + one_of_k_encoding(atom.GetDegree(), list(range(11)))
        + one_of_k_encoding(atom.GetTotalNumHs(), list(range(11)))
        + one_of_k_encoding(implicit_valence, list(range(11)))
        + [atom.GetIsAromatic()]
    )
    feature = np.asarray(values, dtype=np.float32)
    return feature / feature.sum()


@dataclass(frozen=True)
class GraphDTAGraph:
    x: torch.Tensor
    edge_index: torch.Tensor


def smile_to_graph(smiles: str) -> GraphDTAGraph:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    x = torch.from_numpy(np.stack([atom_features(atom) for atom in mol.GetAtoms()]).astype(np.float32))
    edges: list[tuple[int, int]] = []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(begin, end), (end, begin)])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
    return GraphDTAGraph(x=x, edge_index=edge_index)


def load_graphdta_data(data_dir: str | Path, fraction: float = 1.0, val_fraction: float = 0.10, seed: int = 42, log_transform: bool = True, fold_index: int | None = None, num_folds: int = 6) -> dict:
    data_dir = Path(data_dir)
    if log_transform and data_dir.name.lower() == "kiba":
        raise ValueError("KIBA affinities are already pKd; use log_transform=False")
    proteins = json.loads((data_dir / "proteins.txt").read_text())
    ligands = json.loads((data_dir / "ligands_can.txt").read_text())
    Y = pickle.loads((data_dir / "Y").read_bytes(), encoding="latin1")
    Y = np.asarray(Y, dtype=np.float64)
    if log_transform:
        with np.errstate(divide="ignore"):
            Y = 9.0 - np.log10(Y)

    protein_names = list(proteins)
    drug_ids = list(ligands)
    smiles = [ligands[drug_id] for drug_id in drug_ids]
    sequences = [proteins[name] for name in protein_names]
    rows, cols = np.where(np.isfinite(Y) & (Y > 0))
    if fold_index is not None:
        if num_folds < 2 or not 0 <= fold_index < num_folds:
            raise ValueError("fold_index must be in [0, num_folds)")
        permutation = np.random.default_rng(seed).permutation(len(rows))
        test_indices = permutation[fold_index::num_folds]
        pool = np.setdiff1d(permutation, test_indices, assume_unique=True)
        split_rng = np.random.default_rng(seed + 1)
        sampled = split_rng.choice(pool, size=int(len(pool) * fraction), replace=False)
        n_val = int(len(sampled) * val_fraction)
        val_sel = split_rng.choice(len(sampled), size=n_val, replace=False)
        train_sel = np.setdiff1d(np.arange(len(sampled)), val_sel)
    else:
        train_folds = json.loads((data_dir / "folds" / "train_fold_setting1.txt").read_text())
        test_indices = json.loads((data_dir / "folds" / "test_fold_setting1.txt").read_text())
        pool = np.array([index for fold in train_folds for index in fold])
        rng = np.random.default_rng(seed)
        sampled = rng.choice(pool, size=int(len(pool) * fraction), replace=False)
        n_val = int(len(sampled) * val_fraction)
        val_sel = rng.choice(len(sampled), size=n_val, replace=False)
        train_sel = np.setdiff1d(np.arange(len(sampled)), val_sel)

    def pairs(indices: np.ndarray):
        return rows[indices], cols[indices]

    return {
        "Y": Y,
        "smiles": smiles,
        "sequences": sequences,
        "protein_names": protein_names,
        "drug_ids": drug_ids,
        "train": pairs(sampled[train_sel]),
        "val": pairs(sampled[val_sel]),
        "test": pairs(np.asarray(test_indices)),
        "fold_index": fold_index,
        "num_folds": num_folds if fold_index is not None else None,
    }


class GraphDTAPairDataset:
    """Cached graphs/proteins for one pair split."""

    def __init__(self, data: dict, split: str) -> None:
        self.data = data
        self.d_idx, self.p_idx = data[split]
        self.graphs = {smiles: smile_to_graph(smiles) for smiles in {data["smiles"][i] for i in self.d_idx}}
        self.proteins = {sequence: encode_protein(sequence) for sequence in {data["sequences"][i] for i in self.p_idx}}

    def __len__(self) -> int:
        return len(self.d_idx)

    def subset(self, indices: np.ndarray) -> GraphDTAPairDataset:
        selected = GraphDTAPairDataset.__new__(GraphDTAPairDataset)
        selected.data = self.data
        selected.d_idx = self.d_idx[indices]
        selected.p_idx = self.p_idx[indices]
        selected.graphs = self.graphs
        selected.proteins = self.proteins
        return selected

    def batch(self, start: int, end: int, device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xs, edge_indices, batches, targets, labels = [], [], [], [], []
        offset = 0
        for graph_id, idx in enumerate(range(start, end)):
            drug, protein = int(self.d_idx[idx]), int(self.p_idx[idx])
            graph = self.graphs[self.data["smiles"][drug]]
            num_nodes = graph.x.size(0)
            xs.append(graph.x)
            edge_indices.append(graph.edge_index + offset)
            batches.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
            targets.append(self.proteins[self.data["sequences"][protein]])
            labels.append(self.data["Y"][drug, protein])
            offset += num_nodes
        return (
            torch.cat(xs).to(device),
            torch.cat(edge_indices, dim=1).to(device),
            torch.cat(batches).to(device),
            torch.stack(targets).to(device),
            torch.tensor(labels, dtype=torch.float32).to(device),
        )
