"""B2–B6 stubs compile and return one logit per node."""

from __future__ import annotations

import numpy as np
import torch

from models.baselines.gat import GatControl
from models.baselines.gcn import HomogeneousGcn
from models.baselines.hierarchical_gat import HierarchicalGatControl
from models.baselines.sage import GraphSageControl
from models.baselines.type_gnn import TypeConditionedGnn
from training.graphs_pyg import edge_index_from_undirected, scenario_to_data


def _graph(n_nodes: int = 4):
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    features = np.zeros((n_nodes, 9), dtype=np.float32)
    features[:, -1] = 1.0
    return scenario_to_data(
        features,
        0,
        edge_index_from_undirected(adjacency),
        feeder="toy",
        fault_type="SLG",
    )


def test_stub_forwards_match_n_nodes() -> None:
    graph = _graph()
    models = [
        HomogeneousGcn(),
        GatControl(),
        GraphSageControl(),
        TypeConditionedGnn(),
        HierarchicalGatControl(),
    ]
    for model in models:
        model.eval()
        logits = model(graph)
        assert tuple(logits.shape) == (4,), type(model).__name__
        assert torch.isfinite(logits).all()
