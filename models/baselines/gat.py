"""B3: GATv2 attention baseline on the nine released node channels (or the 43 relative features), trainable like the GGNN.

``graph_layers`` stacked GATv2 layers (multi-head, concatenated) followed by a linear head that gives one logit per
node. ``encode`` takes a same-feeder batch [batch, nodes, channels] and runs it as one large graph made of disjoint
copies of the feeder, which is how PyTorch Geometric batches graphs.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv

from models.baselines.features import N_RELATIVE_FEATURES, RAW_FEATURES, RELATIVE_FEATURES, check_feature_set, relative_features


class GatControl(nn.Module):
    def __init__(
        self,
        in_channels: int = 9,
        hidden_dim: int = 32,
        dropout: float = 0.0,
        graph_layers: int = 2,
        heads: int = 4,
        feature_set: str = RAW_FEATURES,
    ) -> None:
        super().__init__()
        if graph_layers < 1 or heads < 1:
            raise ValueError("graph_layers and heads must be >= 1")
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        check_feature_set(feature_set)
        if feature_set == RELATIVE_FEATURES and in_channels != 9:
            raise ValueError("relative43 is computed from the nine released channels")
        self.in_channels = in_channels
        self.feature_set = feature_set
        self.graph_layers = graph_layers
        first_in = N_RELATIVE_FEATURES if feature_set == RELATIVE_FEATURES else in_channels
        self.convs = nn.ModuleList(
            GATv2Conv(first_in if layer == 0 else hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)
            for layer in range(graph_layers)
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.score_head = nn.Linear(hidden_dim, 1)

    def encode(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Logits [batch, nodes] for features [batch, nodes, channels] (or [nodes] for [nodes, channels])."""

        squeeze = features.dim() == 2
        batched = features.unsqueeze(0) if squeeze else features
        if self.feature_set == RELATIVE_FEATURES:
            batched = relative_features(batched)
        batch_size, n_nodes, channels = batched.shape
        offsets = torch.arange(batch_size, device=batched.device).repeat_interleave(edge_index.shape[1]) * n_nodes
        edges = edge_index.repeat(1, batch_size) + offsets.unsqueeze(0)
        hidden = batched.reshape(batch_size * n_nodes, channels)
        for conv in self.convs:
            hidden = self.dropout(conv(hidden, edges).relu())
        logits = self.score_head(hidden).view(batch_size, n_nodes)
        return logits.squeeze(0) if squeeze else logits

    def forward(self, graph: Data) -> torch.Tensor:
        return self.encode(graph.x, graph.edge_index)

    def score(self, graph: Data) -> torch.Tensor:
        was_training = self.training
        self.eval()
        with torch.no_grad():
            logits = self.encode(graph.x, graph.edge_index)
        if was_training:
            self.train()
        return logits
