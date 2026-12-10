"""Harness probe must score variable-size graphs."""

from __future__ import annotations

import numpy as np
import torch

from training.graphs_pyg import edge_index_from_undirected, scenario_to_data
from training.probe import HarnessProbe, count_parameters


def _graph(n_nodes: int, target: int):
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    features = np.ones((n_nodes, 9), dtype=np.float32)
    return scenario_to_data(
        features,
        target,
        edge_index_from_undirected(adjacency),
        feeder="toy",
        fault_type="SLG",
        max_nodes=200,
    )


def test_probe_forward_two_graph_sizes() -> None:
    probe = HarnessProbe(in_channels=9, hidden_dim=8, n_layers=1)
    four = probe(_graph(4, 1))
    six = probe(_graph(6, 2))
    assert tuple(four.shape) == (4,)
    assert tuple(six.shape) == (6,)
    assert count_parameters(probe) > 1


def test_probe_logits_are_finite() -> None:
    probe = HarnessProbe(in_channels=9, hidden_dim=8)
    logits = probe(_graph(4, 0))
    assert torch.isfinite(logits).all()
