"""eval.score_graphs wraps locked localization metrics for a NodeScorer."""

from __future__ import annotations

import numpy as np
import torch

from data.graphs import all_pairs_hops, as_undirected_binary
from eval.score import score_graphs
from models.baselines.ggnn import ChenGgnn
from training.graphs_pyg import edge_index_from_undirected, scenario_to_data


def test_score_graphs_on_path() -> None:
    adjacency = np.zeros((4, 4), dtype=np.float32)
    for node in range(3):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    hops = all_pairs_hops(as_undirected_binary(adjacency))
    graph = scenario_to_data(
        np.eye(4, 9, dtype=np.float32),
        3,
        edge_index_from_undirected(adjacency),
        feeder="path4",
        fault_type="SLG",
    )
    model = ChenGgnn(in_channels=9, hidden_dim=8, message_steps=2)
    scores = score_graphs(
        model,
        [graph],
        hops_by_feeder={"path4": hops},
        diameter_by_feeder={"path4": 3},
        device=torch.device("cpu"),
    )
    assert scores.n_scenarios == 1
    assert 0.0 <= scores.top1 <= 1.0
    assert scores.wbe_hops >= 0.0
