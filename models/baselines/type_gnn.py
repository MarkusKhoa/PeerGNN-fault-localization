"""B5: type-conditioned message control without resistance heads."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv


class TypeConditionedGnn(nn.Module):
    """Gate node features by OpenDSS type code (channel 8), then SAGE."""

    def __init__(
        self,
        in_channels: int = 9,
        hidden_dim: int = 32,
        dropout: float = 0.0,
        n_types: int = 13,
    ) -> None:
        super().__init__()
        self.type_embed = nn.Embedding(n_types, hidden_dim)
        self.input = nn.Linear(in_channels, hidden_dim)
        self.conv = SAGEConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.score_head = nn.Linear(hidden_dim, 1)

    def forward(self, graph: Data) -> torch.Tensor:
        type_codes = graph.x[:, -1].round().long().clamp(min=0, max=self.type_embed.num_embeddings - 1)
        gated = self.input(graph.x) * torch.sigmoid(self.type_embed(type_codes))
        hidden = self.conv(gated, graph.edge_index).relu()
        hidden = self.dropout(hidden)
        return self.score_head(hidden).squeeze(-1)

    def score(self, graph: Data) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(graph)
