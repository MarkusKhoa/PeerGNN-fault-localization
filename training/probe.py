"""One-layer GCN node scorer used only to prove the harness. Not a baseline."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


class HarnessProbe(nn.Module):
    """Inductive per-node logit head. Variable n_nodes across feeders is required."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 32,
        n_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be >= 1")
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1")
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        layers: list[GCNConv] = [GCNConv(in_channels, hidden_dim)]
        for _ in range(n_layers - 1):
            layers.append(GCNConv(hidden_dim, hidden_dim))
        self.convs = nn.ModuleList(layers)
        self.dropout = dropout
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, graph: Data) -> torch.Tensor:
        """Return logits of shape [n_nodes] for one scenario graph."""

        hidden = graph.x
        for conv in self.convs:
            hidden = conv(hidden, graph.edge_index).relu()
            if self.dropout > 0.0:
                hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.score(hidden).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Trainable parameter count."""

    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
