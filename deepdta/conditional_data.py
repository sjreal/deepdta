"""Drug-target pair dataset for DeepDTAGen conditional fine-tuning."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from deepdta.cache_identity import atomic_torch_save, file_sha256, tokenizer_fingerprint
from deepdta.deepdtagen_data import DrugGraph, encode_protein, smile_to_graph
from deepdta.deepdtagen_generation import DeepDTAGenTokenizer


class DeepDTAGenPairDataset:
    def __init__(self, csv_path: str | Path, tokenizer: DeepDTAGenTokenizer, cache_path: str | Path | None = None, limit: int | None = None) -> None:
        self.csv_path = Path(csv_path)
        self.tokenizer = tokenizer
        with self.csv_path.open(newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if limit is not None:
            self.rows = self.rows[:limit]
        for row in self.rows:
            row["affinity"] = float(row["affinity"])
        self.cache_path = Path(cache_path) if cache_path else None
        self.csv_sha256 = file_sha256(self.csv_path)
        self.tokenizer_sha256 = tokenizer_fingerprint(tokenizer)
        self.limit = limit
        identity = {
            "format": 2,
            "csv_sha256": self.csv_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "limit": self.limit,
            "rows": len(self.rows),
        }
        payload = None
        if self.cache_path and self.cache_path.exists():
            try:
                candidate = torch.load(self.cache_path, map_location="cpu", weights_only=False)
            except Exception:  # noqa: BLE001 - rebuild truncated or incompatible cache archives
                candidate = None
            if isinstance(candidate, dict) and candidate.get("format") == 2:
                if any(candidate.get(key) != value for key, value in identity.items()):
                    raise ValueError(f"Stale or incompatible cache: {self.cache_path}")
                payload = candidate
        if payload is None:
            graph_cache: dict[str, DrugGraph] = {}
            protein_cache: dict[str, torch.Tensor] = {}
            self.graphs, self.proteins, self.tokens = [], [], []
            for row in self.rows:
                smiles = row["compound_iso_smiles"]
                sequence = row["target_sequence"]
                if smiles not in graph_cache:
                    graph_cache[smiles] = smile_to_graph(smiles)
                if sequence not in protein_cache:
                    protein_cache[sequence] = encode_protein(sequence)
                self.graphs.append(graph_cache[smiles])
                self.proteins.append(protein_cache[sequence])
                self.tokens.append(torch.tensor(tokenizer.parse(row["target_smiles"]), dtype=torch.long))
            if self.cache_path:
                atomic_torch_save(
                    {
                        **identity,
                        "graphs": [(graph.x, graph.edge_index) for graph in self.graphs],
                        "proteins": self.proteins,
                        "tokens": self.tokens,
                    },
                    self.cache_path,
                )
        else:
            self.graphs = [DrugGraph(x=x, edge_index=edge_index) for x, edge_index in payload["graphs"]]
            self.proteins = payload["proteins"]
            self.tokens = payload["tokens"]

    def __len__(self) -> int:
        return len(self.rows)

    def subset(self, indices) -> DeepDTAGenPairDataset:
        selected = DeepDTAGenPairDataset.__new__(DeepDTAGenPairDataset)
        selected.csv_path = self.csv_path
        selected.tokenizer = self.tokenizer
        selected.cache_path = None
        selected.csv_sha256 = self.csv_sha256
        selected.tokenizer_sha256 = self.tokenizer_sha256
        selected.limit = self.limit
        selected.rows = [self.rows[int(index)] for index in indices]
        selected.graphs = [self.graphs[int(index)] for index in indices]
        selected.proteins = [self.proteins[int(index)] for index in indices]
        selected.tokens = [self.tokens[int(index)] for index in indices]
        return selected

    def batch(self, indices, device: str | torch.device = "cpu"):
        xs, edge_indices, batches, sizes, targets, affinities, sequences = [], [], [], [], [], [], []
        offset = 0
        for graph_id, index in enumerate(indices):
            index = int(index)
            graph = self.graphs[index]
            num_nodes = graph.x.size(0)
            xs.append(graph.x)
            edge_indices.append(graph.edge_index + offset)
            batches.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
            sizes.append(num_nodes)
            targets.append(self.proteins[index])
            affinities.append(self.rows[index]["affinity"])
            sequences.append(self.tokens[index])
            offset += num_nodes
        target_seq = pad_sequence(sequences, batch_first=True, padding_value=self.tokenizer.s2i["<pad>"])
        return (
            torch.cat(xs).to(device),
            torch.cat(edge_indices, dim=1).to(device),
            torch.cat(batches).to(device),
            torch.tensor(sizes, dtype=torch.long, device=device),
            torch.stack(targets).to(device),
            torch.tensor(affinities, dtype=torch.float32, device=device),
            target_seq.to(device),
        )
