"""B2: homogeneous GCN control. Compile-able stub for later training."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


class HomogeneousGcn(nn.Module):
    """Two-layer GCN, per-node logit."""

    def __init__(self, in_channels: int = 9, hidden_dim: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.score_head = nn.Linear(hidden_dim, 1)

    def forward(self, graph: Data) -> torch.Tensor:
        hidden = self.conv1(graph.x, graph.edge_index).relu()
        hidden = self.dropout(hidden)
        hidden = self.conv2(hidden, graph.edge_index).relu()
        return self.score_head(hidden).squeeze(-1)

    def score(self, graph: Data) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(graph)
