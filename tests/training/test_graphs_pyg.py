"""PyG conversion on a 4-node path; large graphs are refused."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from data.loaders import ScenarioBatch
from training.graphs_pyg import batch_to_data_list, edge_index_from_undirected, scenario_to_data


def _path_adjacency(n_nodes: int = 4) -> np.ndarray:
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    return adjacency


def test_path_edge_index_is_undirected_coo() -> None:
    edge_index = edge_index_from_undirected(_path_adjacency())
    pairs = {tuple(edge.tolist()) for edge in edge_index.T}
    assert (0, 1) in pairs and (1, 0) in pairs
    assert (1, 2) in pairs and (2, 3) in pairs
    assert (0, 3) not in pairs
    assert edge_index.dtype == torch.long


def test_scenario_to_data_on_four_node_path() -> None:
    features = np.arange(36, dtype=np.float32).reshape(4, 9)
    graph = scenario_to_data(
        features,
        target=2,
        edge_index=edge_index_from_undirected(_path_adjacency()),
        feeder="IEEE34",
        fault_type="SLG",
        max_nodes=200,
    )
    assert graph.x.shape == (4, 9)
    assert int(graph.y.item()) == 2
    assert graph.n_nodes == 4


def test_refuses_n_nodes_above_max() -> None:
    features = np.zeros((201, 9), dtype=np.float32)
    edge_index = edge_index_from_undirected(_path_adjacency(201))
    with pytest.raises(ValueError, match="max_nodes"):
        scenario_to_data(
            features,
            target=0,
            edge_index=edge_index,
            feeder="EPRIckt24",
            fault_type="SLG",
            max_nodes=200,
        )


def test_batch_to_data_list_respects_limit() -> None:
    features = np.zeros((5, 4, 9), dtype=np.float32)
    batch = ScenarioBatch(
        feeder="IEEE34",
        fault_type="SLG",
        features=features,
        targets=np.array([0, 1, 2, 3, 0], dtype=np.int64),
        feeder_index=np.zeros(5, dtype=np.int64),
        source_path=Path("IEEE34_SLG.pt"),
    )
    graphs = batch_to_data_list(batch, _path_adjacency(), max_nodes=200, limit=2)
    assert len(graphs) == 2
    assert int(graphs[1].y.item()) == 1
