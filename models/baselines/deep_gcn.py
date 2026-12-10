"""B7: Deep-GCN (Chen, Hu, Zhang, Yu, He, IEEE JSAC 2020, arXiv 1812.09464), adapted to node-level scoring.

Original: three Chebyshev spectral graph convolutions (256 filters, polynomial orders K = 3, 4, 5), the result is
flattened to a vector of n * 256 values and passed to two fully connected layers (512 and 256 units, dropout 0.5) whose
softmax output has one class per bus. That head ties the network to the bus count of a single feeder, so the original
cannot be trained on one feeder and tested on another.

Adaptation used here (the only way to run it on the unseen-feeder splits): the flatten and the n-way output layer are
replaced by a node-wise MLP shared by all nodes (256 -> 512 -> 256 -> 1) that gives one logit per node, so ``encode``
has the same contract as the other baselines. The global mixing of the original fully connected layers is lost. Also
different from the paper: nine released channels (or the 43 relative features) instead of 12 phasor values, the
physical edges instead of its Gaussian-kernel distance graph, and the shared harness training protocol.

``graph_layers`` keeps the first ``graph_layers`` entries of K = (3, 4, 5) (the paper varies depth from 1 to 3 layers).
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import ChebConv

from models.baselines.features import N_RELATIVE_FEATURES, RAW_FEATURES, RELATIVE_FEATURES, check_feature_set, relative_features

CHEBYSHEV_ORDERS = (3, 4, 5)
HEAD_WIDTHS = (512, 256)


class DeepGcn(nn.Module):
    def __init__(
        self,
        in_channels: int = 9,
        hidden_dim: int = 256,
        dropout: float = 0.5,
        graph_layers: int = 3,
        feature_set: str = RAW_FEATURES,
    ) -> None:
        super().__init__()
        if not 1 <= graph_layers <= len(CHEBYSHEV_ORDERS):
            raise ValueError(f"graph_layers must be in 1..{len(CHEBYSHEV_ORDERS)}")
        check_feature_set(feature_set)
        if feature_set == RELATIVE_FEATURES and in_channels != 9:
            raise ValueError("relative43 is computed from the nine released channels")
        self.in_channels = in_channels
        self.feature_set = feature_set
        self.graph_layers = graph_layers
        first_in = N_RELATIVE_FEATURES if feature_set == RELATIVE_FEATURES else in_channels
        self.convs = nn.ModuleList(
            ChebConv(first_in if layer == 0 else hidden_dim, hidden_dim, K=CHEBYSHEV_ORDERS[layer], normalization="sym")
            for layer in range(graph_layers)
        )
        wide, narrow = HEAD_WIDTHS
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, wide),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(wide, narrow),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(narrow, 1),
        )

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
            hidden = conv(hidden, edges).relu()
        logits = self.head(hidden).view(batch_size, n_nodes)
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
