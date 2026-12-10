"""Tests for the pure helpers in eval.leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from eval.leakage import (
    chance_levels,
    exact_overlap,
    location_bootstrap_ci,
    paired_location_ci,
    permutation_gap,
    permute_graph,
)
from models.proposed.contrast_gnn import ContrastGnn


def _chain_edges(n: int) -> torch.Tensor:
    src = list(range(n - 1)) + list(range(1, n))
    dst = list(range(1, n)) + list(range(n - 1))
    return torch.tensor([src, dst], dtype=torch.long)


def test_permute_graph_relabels_features_edges_and_targets_consistently() -> None:
    n = 5
    x = torch.arange(n * 3, dtype=torch.float32).reshape(1, n, 3)
    edges = _chain_edges(n)
    perm = torch.tensor([3, 1, 4, 0, 2])
    x_new, edges_new, inverse = permute_graph(x, edges, perm)
    assert torch.equal(x_new[0, 0], x[0, 3])  # new node 0 is old node 3
    assert torch.equal(inverse[perm], torch.arange(n))
    # An edge (a, b) in the old labels is (inverse[a], inverse[b]) in the new labels.
    old_set = {(int(a), int(b)) for a, b in edges.t()}
    new_set = {(int(a), int(b)) for a, b in edges_new.t()}
    assert new_set == {(int(inverse[a]), int(inverse[b])) for a, b in old_set}


def test_contrast_gnn_does_not_read_node_positions() -> None:
    torch.manual_seed(0)
    n = 9
    x = torch.rand(4, n, 9)
    x[..., 8] = torch.tensor([0, 2, 2, 5, 0, 2, 4, 5, 10], dtype=torch.float32)  # node types, one source node
    model = ContrastGnn(graph_layers=2, hidden_dim=16, heads=2)
    gap, same, scale = permutation_gap(model, x, _chain_edges(n), seed=1)
    assert gap / scale < 1e-4
    assert same == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_permutation_gap_keeps_indices_on_the_feature_device() -> None:
    torch.manual_seed(0)
    n = 9
    x = torch.rand(2, n, 9, device="cuda")
    x[..., 8] = torch.tensor([0, 2, 2, 5, 0, 2, 4, 5, 10], dtype=torch.float32, device="cuda")
    model = ContrastGnn(graph_layers=1, hidden_dim=16, heads=2).to("cuda")
    gap, same, scale = permutation_gap(model, x, _chain_edges(n), seed=2)  # edge_index is on the CPU on purpose
    assert gap / scale < 1e-4 and same == 1.0


def test_exact_overlap_counts_shared_hashes() -> None:
    assert exact_overlap(["a", "b", "c", "c"], ["c", "d"]) == 2
    assert exact_overlap([], ["a"]) == 0
    assert exact_overlap(["a"], []) == 0


def _frame(hit: list[int], target: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"target": target, "top1": hit})


def test_location_bootstrap_interval_brackets_the_estimate_and_resamples_locations() -> None:
    # 4 locations x 5 scenarios; locations 0 and 1 always right, locations 2 and 3 always wrong.
    frame = _frame([1] * 10 + [0] * 10, [0] * 5 + [1] * 5 + [2] * 5 + [3] * 5)
    mean, low, high = location_bootstrap_ci(frame, n_boot=500, seed=0)
    assert mean == pytest.approx(0.5)
    assert low <= mean <= high
    assert high - low > 0.2  # four locations only: the interval must be wide, not the 20-scenario one


def test_paired_location_ci_detects_a_clear_difference() -> None:
    targets = list(range(30)) * 2
    a = _frame([1] * 60, targets)
    b = _frame([0] * 60, targets)
    mean, low, high = paired_location_ci(a, b, n_boot=300, seed=0)
    assert mean == pytest.approx(1.0) and low > 0.9 and high == pytest.approx(1.0)
    with pytest.raises(ValueError):
        paired_location_ci(_frame([1], [0]), _frame([1], [1]))


def test_chance_levels_uniform_and_type_prior() -> None:
    types = [0, 2, 2, 2, 5]  # one bus, three loads, one transformer
    targets = [1, 2, 3, 3, 0]  # four of five faults are on loads (nodes 1, 2, 3), one on the bus
    out = chance_levels(types, targets)
    assert out["uniform"] == pytest.approx(0.2)
    assert out["type_prior"] == pytest.approx(0.8 / 3)  # best single type: loads, 80% of faults spread over 3 nodes
