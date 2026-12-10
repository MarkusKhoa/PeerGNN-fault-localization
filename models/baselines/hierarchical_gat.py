"""B6: hierarchical attention control without branch z. Compile-able stub."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv


class HierarchicalGatControl(nn.Module):
    """GATv2 encoder plus a hop-bucket readout filled in Step 4b/5."""

    def __init__(self, in_channels: int = 9, hidden_dim: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv = GATv2Conv(in_channels, hidden_dim, heads=1, dropout=dropout)
        self.section = nn.Linear(hidden_dim, hidden_dim)
        self.score_head = nn.Linear(hidden_dim, 1)

    def forward(self, graph: Data) -> torch.Tensor:
        hidden = self.conv(graph.x, graph.edge_index).relu()
        hidden = self.section(hidden).relu()
        return self.score_head(hidden).squeeze(-1)

    def score(self, graph: Data) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(graph)
