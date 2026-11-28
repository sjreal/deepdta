"""Native PyTorch GraphDTA GIN model.

This follows the official GraphDTA GINConvNet architecture: five GIN convolution
blocks, batch normalization, global addition pooling, a protein CNN, and a dense
affinity head. Native scatter operations avoid compiled PyG extensions.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn
from torch.nn import Linear, ReLU, Sequential


class GINConv(nn.Module):
    """PyG-compatible GIN convolution with additive neighbor aggregation."""

    def __init__(self, nn_module: nn.Module) -> None:
        super().__init__()
        self.nn = nn_module
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        row, col = edge_index
        messages = torch.zeros_like(x)
        messages.scatter_add_(0, row.unsqueeze(1).expand(-1, x.size(1)), x[col])
        return self.nn((1.0 + self.eps) * x + messages)


def global_add_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
    pooled = x.new_zeros((num_graphs, x.size(1)))
    pooled.scatter_add_(0, batch.unsqueeze(1).expand(-1, x.size(1)), x)
    return pooled


class GraphDTADataParallel(nn.DataParallel):
    """DataParallel that partitions whole graphs and remaps local node indices."""

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.device_ids:
            return self.module(x, edge_index, batch, target)
        num_graphs = target.size(0)
        if num_graphs < len(self.device_ids):
            return self.module(x, edge_index, batch, target)
        graph_chunks = torch.tensor_split(torch.arange(num_graphs, device=x.device), len(self.device_ids))
        scattered_inputs = []
        for gpu, graph_ids in zip(self.device_ids, graph_chunks):
            node_mask = (batch.unsqueeze(1) == graph_ids.unsqueeze(0)).any(dim=1)
            node_indices = node_mask.nonzero(as_tuple=False).squeeze(1)
            node_map = torch.full((x.size(0),), -1, dtype=torch.long, device=x.device)
            node_map[node_indices] = torch.arange(node_indices.numel(), device=x.device)
            graph_map = torch.full((num_graphs,), -1, dtype=torch.long, device=x.device)
            graph_map[graph_ids] = torch.arange(graph_ids.numel(), device=x.device)
            edge_graph = graph_map[batch[edge_index[0]]]
            edge_mask = edge_graph >= 0
            local_edges = node_map[edge_index[:, edge_mask]]
            scattered_inputs.append(
                (
                    x[node_indices].to(gpu),
                    local_edges.to(gpu),
                    graph_map[batch[node_indices]].to(gpu),
                    target[graph_ids].to(gpu),
                )
            )
        inputs = tuple(scattered_inputs)
        module_kwargs = tuple({} for _ in self.device_ids)
        replicas = self.replicate(self.module, self.device_ids[: len(inputs)])
        outputs = self.parallel_apply(replicas, inputs, module_kwargs)
        return self.gather(outputs, self.output_device)


class GINConvNet(nn.Module):
    """Official GraphDTA GINConvNet affinity model."""

    _forward_devices: ClassVar[list[int]] = []

    def __init__(
        self,
        n_output: int = 1,
        num_features_xd: int = 78,
        num_features_xt: int = 25,
        n_filters: int = 32,
        embed_dim: int = 128,
        output_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        dim = 32
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.n_output = n_output

        self.conv1 = GINConv(Sequential(Linear(num_features_xd, dim), ReLU(), Linear(dim, dim)))
        self.bn1 = nn.BatchNorm1d(dim)
        self.conv2 = GINConv(Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)))
        self.bn2 = nn.BatchNorm1d(dim)
        self.conv3 = GINConv(Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)))
        self.bn3 = nn.BatchNorm1d(dim)
        self.conv4 = GINConv(Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)))
        self.bn4 = nn.BatchNorm1d(dim)
        self.conv5 = GINConv(Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim)))
        self.bn5 = nn.BatchNorm1d(dim)
        self.fc1_xd = Linear(dim, output_dim)

        self.embedding_xt = nn.Embedding(num_features_xt + 1, embed_dim)
        self.conv_xt_1 = nn.Conv1d(in_channels=1000, out_channels=n_filters, kernel_size=8)
        self.fc1_xt = Linear(n_filters * 121, output_dim)

        self.fc1 = Linear(output_dim * 2, 1024)
        self.fc2 = Linear(1024, 256)
        self.out = Linear(256, n_output)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            GINConvNet._forward_devices.append(torch.cuda.current_device())
        x = self.bn1(self.relu(self.conv1(x, edge_index)))
        x = self.bn2(self.relu(self.conv2(x, edge_index)))
        x = self.bn3(self.relu(self.conv3(x, edge_index)))
        x = self.bn4(self.relu(self.conv4(x, edge_index)))
        x = self.bn5(self.relu(self.conv5(x, edge_index)))
        x = global_add_pool(x, batch)
        x = self.relu(self.fc1_xd(x))
        x = nn.functional.dropout(x, p=0.2, training=self.training)

        embedded = self.embedding_xt(target)
        protein = self.conv_xt_1(embedded).reshape(embedded.size(0), -1)
        protein = self.fc1_xt(protein)

        combined = torch.cat((x, protein), dim=1)
        combined = self.dropout(self.relu(self.fc1(combined)))
        combined = self.dropout(self.relu(self.fc2(combined)))
        return self.out(combined)
