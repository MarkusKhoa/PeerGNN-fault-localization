"""BFS hops on undirected A; published D is not used as hops."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from data.graphs import all_pairs_hops, as_undirected_binary, diameter_from_hops, load_adjacency_matrix, save_hop_matrix


def test_path_hops_match_index_distance() -> None:
    adjacency = np.zeros((4, 4), dtype=np.float32)
    for node in range(3):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1
    hops = all_pairs_hops(as_undirected_binary(adjacency))
    for source in range(4):
        for destination in range(4):
            assert hops[source, destination] == abs(source - destination)
    assert diameter_from_hops(hops) == 3


def test_directed_edge_is_symmetrized() -> None:
    directed = np.zeros((3, 3), dtype=np.float32)
    directed[0, 1] = 1
    directed[1, 2] = 1
    hops = all_pairs_hops(as_undirected_binary(directed))
    assert hops[2, 0] == 2
    assert hops[0, 2] == 2


def test_save_hop_matrix_refuses_datasets_tree(tmp_path) -> None:
    hops = np.eye(2, dtype=np.int32)
    forbidden = tmp_path / "Datasets" / "Distance_Matrices" / "hops.npz"
    forbidden.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="Datasets"):
        save_hop_matrix(forbidden, hops)


def test_fake_distance_matrix_disagrees_with_hops(tmp_path) -> None:
    adjacency = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    hops = all_pairs_hops(as_undirected_binary(adjacency))
    fake_distance = hops.astype(np.float32) + 3.0
    np.fill_diagonal(fake_distance, 0.0)
    dist_path = tmp_path / "D.pt"
    torch.save(torch.from_numpy(fake_distance), dist_path)
    loaded = load_adjacency_matrix(dist_path)
    finite = hops >= 0
    disagrees = bool(np.any(np.abs(loaded[finite] - hops[finite]) > 1e-5))
    assert disagrees
