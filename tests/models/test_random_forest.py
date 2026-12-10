"""B0 per-node RF scores two graph sizes and never trains on DISCOp21."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from data.graphs import FeederGraph, all_pairs_hops, as_undirected_binary
from data.loaders import ScenarioBatch
from data.splits import SplitSpec
from eval.score import score_graphs
from models.baselines.random_forest import RandomForestScorer, stack_node_rows, _negative_indices
from training.dataset import FeederCache, ScenarioGraphDataset
from training.graphs_pyg import edge_index_from_undirected


def _path_cache(feeder: str, n_nodes: int, n_scenarios: int, target: int) -> FeederCache:
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    binary = as_undirected_binary(adjacency)
    hops = all_pairs_hops(binary)
    features = np.ones((n_scenarios, n_nodes, 9), dtype=np.float32)
    features[:, target, 0] = 3.0
    batch = ScenarioBatch(
        feeder=feeder,
        fault_type="SLG",
        features=features,
        targets=np.full(n_scenarios, target, dtype=np.int64),
        feeder_index=np.zeros(n_scenarios, dtype=np.int64),
        source_path=Path(f"{feeder}_SLG.pt"),
    )
    graph = FeederGraph(
        name=feeder,
        n_nodes=n_nodes,
        adjacency_undirected=binary.astype(np.float32),
        hops=hops,
        diameter=int(n_nodes - 1),
    )
    return FeederCache(batch=batch, graph=graph, edge_index=edge_index_from_undirected(adjacency))


def _dataset() -> ScenarioGraphDataset:
    caches = {
        ("IEEE34", "SLG"): _path_cache("IEEE34", 4, 3, target=1),
        ("IEEE123", "SLG"): _path_cache("IEEE123", 6, 2, target=2),
    }
    index = [("IEEE34", "SLG", 0), ("IEEE34", "SLG", 1), ("IEEE123", "SLG", 0)]
    return ScenarioGraphDataset.from_parts(caches, index)


def test_rf_scores_two_graph_sizes() -> None:
    dataset = _dataset()
    assert "DISCOp21" not in dataset.feeders()
    scorer = RandomForestScorer(n_estimators=8, n_jobs=1, random_state=0, negative_ratio=2)
    scorer.fit(dataset, np.random.default_rng(0))
    four = scorer.score(dataset[0])
    six = scorer.score(dataset[2])
    assert four.shape == (4,)
    assert six.shape == (6,)
    assert np.isfinite(four).all()
    scores = score_graphs(
        scorer,
        dataset,
        dataset.hops_by_feeder(),
        dataset.diameter_by_feeder(),
        torch.device("cpu"),
        from_logits=True,
    )
    assert scores.n_scenarios == 3
    assert 0.0 <= scores.top1 <= 1.0


def test_discop21_rejected_in_train_feeders() -> None:
    spec = SplitSpec(
        name="leak",
        train_feeders=("DISCOp21",),
        test_feeders=("IEEE34",),
        fault_types=("SLG",),
    )
    with pytest.raises(ValueError, match="DISCOp21"):
        ScenarioGraphDataset(Path("."), spec, role="train")


def test_epri_negative_ratio_subsamples() -> None:
    rng = np.random.default_rng(0)
    chosen = _negative_indices(40, target=3, feeder="EPRIckt5", negative_ratio=16, rng=rng)
    assert chosen.shape == (16,)
    ieee = _negative_indices(40, target=3, feeder="IEEE34", negative_ratio=16, rng=rng)
    assert ieee.shape == (39,)


def test_all_nodes_matrix_is_scenarios_times_nodes() -> None:
    dataset = _dataset()
    matrix, labels = stack_node_rows(dataset, np.random.default_rng(0), negative_ratio=None)
    n_rows = 2 * 4 + 1 * 6
    assert matrix.shape == (n_rows, 9)
    assert labels.shape == (n_rows,)
    assert int(labels.sum()) == 3


def test_epri_all_nodes_is_not_subsampled() -> None:
    cache = _path_cache("EPRIckt5", n_nodes=10, n_scenarios=3, target=1)
    dataset = ScenarioGraphDataset.from_parts({("EPRIckt5", "SLG"): cache}, [("EPRIckt5", "SLG", i) for i in range(3)])
    matrix, labels = stack_node_rows(dataset, np.random.default_rng(0), negative_ratio=None)
    assert matrix.shape == (30, 9)
    assert int(labels.sum()) == 3
