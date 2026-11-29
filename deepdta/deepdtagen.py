"""Affinity-only DeepDTAGen implementation with official checkpoint compatibility.

The released DeepDTAGen affinity checkpoints contain a graph encoder, a gated
protein CNN, and a fully connected predictor. Those components do not require
FairEra or the Transformer decoder during affinity inference, so this module
reproduces them with native PyTorch operations and preserves the original
state-dict key names.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import torch
from torch import nn


def _gcn_norm(edge_index: torch.Tensor, num_nodes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """PyG GCNConv default normalization with added self-loops."""
    row, col = edge_index
    loops = torch.arange(num_nodes, device=edge_index.device)
    loop_index = torch.stack([loops, loops], dim=0)
    edge_index = torch.cat([edge_index, loop_index], dim=1)
    row, col = edge_index
    edge_weight = torch.ones(row.numel(), device=row.device, dtype=torch.float32)
    degree = torch.zeros(num_nodes, device=row.device, dtype=edge_weight.dtype)
    degree.scatter_add_(0, row, edge_weight)
    inv_sqrt = degree.pow(-0.5)
    inv_sqrt = torch.where(torch.isfinite(inv_sqrt), inv_sqrt, torch.zeros_like(inv_sqrt))
    edge_weight = inv_sqrt[row] * edge_weight * inv_sqrt[col]
    return edge_index, edge_weight


class GCNConv(nn.Module):
    """Minimal GCNConv matching the PyG 2.2 parameter names and forward pass."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.empty(out_channels))
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        out = self.lin(x)
        edge_index, edge_weight = _gcn_norm(edge_index, x.size(0))
        edge_weight = edge_weight.to(dtype=out.dtype)
        row, col = edge_index
        messages = out[col] * edge_weight.unsqueeze(1)
        aggregated = torch.zeros_like(out)
        aggregated.scatter_add_(0, row.unsqueeze(1).expand(-1, out.size(1)), messages)
        return aggregated + self.bias


def global_max_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Max-pool node features for each graph in a batch."""
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
    try:
        pooled = x.new_full((num_graphs, x.size(1)), float("-inf"))
        pooled.scatter_reduce_(0, batch.unsqueeze(1).expand(-1, x.size(1)), x, reduce="amax", include_self=True)
        return pooled
    except RuntimeError:
        return torch.stack([x[batch == i].max(dim=0).values for i in range(num_graphs)])


class Encoder(nn.Module):
    """Official DeepDTAGen drug encoder; affinity uses GraphConv1-3 + Drug_FCs."""

    def __init__(self, drug_features: int = 94, dropout: float = 0.2, final_dim: int = 128) -> None:
        super().__init__()
        self.hidden_dim = 376
        self.GraphConv1 = GCNConv(drug_features, drug_features * 2)
        self.GraphConv2 = GCNConv(drug_features * 2, drug_features * 3)
        self.GraphConv3 = GCNConv(drug_features * 3, drug_features * 4)
        self.cond = nn.Linear(96 * 107, self.hidden_dim)
        self.cond2 = nn.Linear(451, self.hidden_dim)
        self.mean = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.var = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.Drug_FCs = nn.Sequential(
            nn.Linear(drug_features * 4, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, final_dim),
        )
        self.Relu_activation = nn.ReLU()
        self.pp_seg_encoding = nn.Parameter(torch.randn(self.hidden_dim))

    def forward_affinity(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        x = self.Relu_activation(self.GraphConv1(x, edge_index))
        x = self.Relu_activation(self.GraphConv2(x, edge_index))
        x = self.Relu_activation(self.GraphConv3(x, edge_index))
        return self.Drug_FCs(global_max_pool(x, batch))


class GatedCNN(nn.Module):
    """Official DeepDTAGen protein encoder."""

    def __init__(self, protein_features: int = 25, num_filters: int = 32, embed_dim: int = 128, final_dim: int = 128, kernel_size: int = 8) -> None:
        super().__init__()
        self.Protein_Embed = nn.Embedding(protein_features + 1, embed_dim)
        self.Protein_Conv1 = nn.Conv1d(1000, num_filters, kernel_size)
        self.Protein_Gate1 = nn.Conv1d(1000, num_filters, kernel_size)
        self.Protein_Conv2 = nn.Conv1d(num_filters, num_filters * 2, kernel_size)
        self.Protein_Gate2 = nn.Conv1d(num_filters, num_filters * 2, kernel_size)
        self.Protein_Conv3 = nn.Conv1d(num_filters * 2, num_filters * 3, kernel_size)
        self.Protein_Gate3 = nn.Conv1d(num_filters * 2, num_filters * 3, kernel_size)
        self.relu = nn.ReLU()
        self.Protein_FC = nn.Linear(96 * 107, final_dim)

    def forward(self, target: torch.Tensor, return_condition: bool = False):
        embed = self.Protein_Embed(target)
        x = self.relu(self.Protein_Conv1(embed) * torch.sigmoid(self.Protein_Gate1(embed)))
        x = self.relu(self.Protein_Conv2(x) * torch.sigmoid(self.Protein_Gate2(x)))
        x = self.relu(self.Protein_Conv3(x) * torch.sigmoid(self.Protein_Gate3(x)))
        projected = self.Protein_FC(x.reshape(x.size(0), -1))
        return (projected, x) if return_condition else projected


class FC(nn.Module):
    """Official DeepDTAGen affinity head."""

    def __init__(self, output_dim: int = 128, n_output: int = 1, dropout: float = 0.3) -> None:
        super().__init__()
        self.FC_layers = nn.Sequential(
            nn.Linear(output_dim * 2, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_output),
        )

    def forward(self, drug_features: torch.Tensor, protein_features: torch.Tensor) -> torch.Tensor:
        return self.FC_layers(torch.cat((drug_features, protein_features), dim=1))


class DeepDTAGenAffinity(nn.Module):
    """Affinity-only view of the official multitask DeepDTAGen checkpoint."""

    _forward_devices: ClassVar[list[int]] = []

    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder()
        self.cnn = GatedCNN()
        self.fc = FC()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            DeepDTAGenAffinity._forward_devices.append(torch.cuda.current_device())
        drug = self.encoder.forward_affinity(x, edge_index, batch)
        protein = self.cnn(target)
        return self.fc(drug, protein)

    @classmethod
    def from_official_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "DeepDTAGenAffinity":
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        affinity_state = {key: value for key, value in state.items() if key.startswith(("encoder.", "cnn.", "fc."))}
        model = cls()
        incompatible = model.load_state_dict(affinity_state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"Checkpoint mismatch: {incompatible}")
        return model.to(device)
