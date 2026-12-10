"""B1: reduced Freitas GGNN (~10k params). T unrolls a shared GRU; params do not grow with T."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data

from models.baselines.features import (
    N_RELATIVE_FEATURES,
    RAW_FEATURES,
    RELATIVE_FEATURES,
    check_feature_set,
    relative_features,
)


def _sparse_sum(hidden: torch.Tensor, edge_index: torch.Tensor, *, reverse: bool) -> torch.Tensor:
    """Sum neighbor states: A @ H or A^T @ H. `hidden` is [batch, nodes, hidden]."""

    if hidden.dim() != 3:
        raise ValueError(f"hidden must be [batch, nodes, hidden], got {tuple(hidden.shape)}")
    if edge_index.dim() != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must be [2, E], got {tuple(edge_index.shape)}")
    batch_size, n_nodes, hidden_dim = hidden.shape
    source, destination = edge_index[0], edge_index[1]
    if reverse:
        source, destination = destination, source
    batch_offsets = torch.arange(batch_size, device=hidden.device, dtype=torch.int64).unsqueeze(1) * n_nodes
    source_flat = (source.unsqueeze(0) + batch_offsets).reshape(-1)
    destination_flat = (destination.unsqueeze(0) + batch_offsets).reshape(-1)
    messages = hidden.reshape(batch_size * n_nodes, hidden_dim).index_select(0, source_flat)
    aggregated = hidden.new_zeros(batch_size * n_nodes, hidden_dim)
    aggregated.index_add_(0, destination_flat, messages)
    return aggregated.view(batch_size, n_nodes, hidden_dim)


class ChenGgnn(nn.Module):
    """Linear embed → T shared GRU steps with (A h, A^T h) → per-node logit.

    Matches Freitas/Coelho GGNN with hidden 32 (~10k params). Message-passing
    steps T are unrolls of one GRUCell, not extra weights.
    """

    def __init__(
        self,
        in_channels: int = 9,
        hidden_dim: int = 32,
        message_steps: int = 8,
        dropout: float = 0.0,
        feature_set: str = RAW_FEATURES,
    ) -> None:
        super().__init__()
        if in_channels < 1 or hidden_dim < 1 or message_steps < 1:
            raise ValueError("in_channels, hidden_dim, and message_steps must be >= 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        check_feature_set(feature_set)
        if feature_set == RELATIVE_FEATURES and in_channels != 9:
            raise ValueError("relative43 is computed from the nine released channels")
        self.in_channels = in_channels
        self.feature_set = feature_set
        self.hidden_dim = hidden_dim
        self.message_steps = message_steps
        embed_in = N_RELATIVE_FEATURES if feature_set == RELATIVE_FEATURES else in_channels
        self.embed = nn.Linear(embed_in, hidden_dim)
        self.gru = nn.GRUCell(2 * hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.score_head = nn.Linear(hidden_dim, 1)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.embed.weight)
        nn.init.zeros_(self.embed.bias)
        nn.init.xavier_normal_(self.score_head.weight)
        nn.init.zeros_(self.score_head.bias)

    def encode(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Logits. `features` is [nodes, channels] or [batch, nodes, channels]."""

        if features.dim() == 2:
            batched = features.unsqueeze(0)
            squeeze = True
        elif features.dim() == 3:
            batched = features
            squeeze = False
        else:
            raise ValueError(f"features must be 2-D or 3-D, got {tuple(features.shape)}")
        if self.feature_set == RELATIVE_FEATURES:
            batched = relative_features(batched)
        hidden = self.embed(batched).relu()
        for _ in range(self.message_steps):
            incoming = _sparse_sum(hidden, edge_index, reverse=False)
            outgoing = _sparse_sum(hidden, edge_index, reverse=True)
            gates = torch.cat((incoming, outgoing), dim=-1)
            hidden = self.gru(gates.reshape(-1, 2 * self.hidden_dim), hidden.reshape(-1, self.hidden_dim))
            hidden = hidden.view(batched.shape[0], batched.shape[1], self.hidden_dim)
        hidden = self.dropout(hidden)
        logits = self.score_head(hidden).squeeze(-1)
        return logits.squeeze(0) if squeeze else logits

    def forward(self, graph: Data) -> torch.Tensor:
        """Logits of shape [n_nodes] for one graph, or [batch, n_nodes] if x is 3-D."""

        return self.encode(graph.x, graph.edge_index)

    def score(self, graph: Data) -> torch.Tensor:
        """NodeScorer adapter for a single scenario graph."""

        was_training = self.training
        self.eval()
        with torch.no_grad():
            logits = self.encode(graph.x, graph.edge_index)
        if was_training:
            self.train()
        if logits.dim() != 1:
            raise ValueError(f"score() expects one graph, got logits {tuple(logits.shape)}")
        return logits
