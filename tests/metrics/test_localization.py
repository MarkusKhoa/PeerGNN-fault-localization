"""Localization metrics on a 4-node path 0-1-2-3 (diameter 3)."""

from __future__ import annotations

import numpy as np
import pytest

from metrics.localization import score_batch, softmax, weighted_f1


def _path_hops(n_nodes: int = 4) -> np.ndarray:
    hops = np.zeros((n_nodes, n_nodes), dtype=np.int32)
    for source in range(n_nodes):
        for destination in range(n_nodes):
            hops[source, destination] = abs(source - destination)
    return hops


def test_exact_node_has_zero_distance_errors() -> None:
    hops = _path_hops()
    logits = np.array([[-10.0, -10.0, -10.0, 10.0]])
    scores = score_batch(logits, y_true=np.array([3]), hops=hops, diameter=3)
    assert scores.top1 == 1.0
    assert scores.top3 == 1.0
    assert scores.top5 == 1.0
    assert scores.bbe_hops == 0.0
    assert scores.wbe_hops == pytest.approx(0.0, abs=1e-6)
    assert scores.bbe_norm == 0.0
    assert scores.coverage_at_r[1] == 1.0


def test_neighbor_argmax_has_bbe_one_and_coverage_at_one() -> None:
    hops = _path_hops()
    logits = np.array([[-10.0, -10.0, 10.0, -10.0]])
    scores = score_batch(logits, y_true=np.array([3]), hops=hops, diameter=3)
    assert scores.top1 == 0.0
    assert scores.bbe_hops == 1.0
    assert scores.bbe_norm == pytest.approx(1.0 / 3.0)
    assert scores.coverage_at_r[1] == 1.0
    assert scores.wbe_hops == pytest.approx(1.0, abs=1e-5)


def test_uniform_mass_matches_mean_hop_from_true_node() -> None:
    hops = _path_hops()
    probabilities = np.full((1, 4), 0.25)
    scores = score_batch(
        probabilities,
        y_true=np.array([0]),
        hops=hops,
        diameter=3,
        from_logits=False,
    )
    expected = float(np.mean([0, 1, 2, 3]))
    assert scores.wbe_hops == pytest.approx(expected)
    assert scores.wbe_norm == pytest.approx(expected / 3.0)


def test_top3_hits_when_true_node_is_third() -> None:
    hops = _path_hops()
    logits = np.array([[3.0, 2.0, 1.0, 0.0]])
    scores = score_batch(logits, y_true=np.array([2]), hops=hops, diameter=3)
    assert scores.top1 == 0.0
    assert scores.top3 == 1.0


def test_weighted_f1_is_one_on_perfect_batch() -> None:
    assert weighted_f1(np.array([0, 1, 1]), np.array([0, 1, 1])) == pytest.approx(1.0)


def test_softmax_rows_sum_to_one() -> None:
    rows = softmax(np.array([[1.0, 1.0, 1.0], [0.0, 10.0, 0.0]]))
    assert rows.sum(axis=1) == pytest.approx([1.0, 1.0])


def test_rejects_nonpositive_diameter() -> None:
    hops = _path_hops()
    with pytest.raises(ValueError, match="diameter"):
        score_batch(np.zeros((1, 4)), np.array([0]), hops, diameter=0)
