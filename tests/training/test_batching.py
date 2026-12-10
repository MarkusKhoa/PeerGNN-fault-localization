"""Same-feeder adaptive mini-batches. Mixed feeders never share a batch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from data.graphs import FeederGraph, all_pairs_hops, as_undirected_binary
from data.loaders import ScenarioBatch
from training.batching import AdaptiveBatcher, adaptive_batch_size, feeder_chunks, stack_same_feeder
from training.dataset import FeederCache, ScenarioGraphDataset
from training.graphs_pyg import edge_index_from_undirected


def _toy_cache(feeder: str, n_nodes: int, n_scenarios: int) -> FeederCache:
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    binary = as_undirected_binary(adjacency)
    hops = all_pairs_hops(binary)
    batch = ScenarioBatch(
        feeder=feeder,
        fault_type="SLG",
        features=np.ones((n_scenarios, n_nodes, 9), dtype=np.float32),
        targets=np.zeros(n_scenarios, dtype=np.int64),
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


def test_adaptive_batch_size_matches_locked_budget() -> None:
    kwargs = {"max_batch": 32, "node_slot_budget": 160000, "training": True}
    assert adaptive_batch_size(2998, 8, **kwargs) == 6
    assert adaptive_batch_size(2998, 32, **kwargs) == 1
    assert adaptive_batch_size(907, 8, **kwargs) == 22
    assert adaptive_batch_size(6058, 8, **kwargs) == 3
    eval_b = adaptive_batch_size(2998, 8, max_batch=32, node_slot_budget=160000, training=False, eval_multiplier=2)
    assert eval_b == 13


def test_stack_same_feeder_shapes() -> None:
    cache = _toy_cache("IEEE34", 4, 5)
    dataset = ScenarioGraphDataset.from_parts({("IEEE34", "SLG"): cache}, [("IEEE34", "SLG", i) for i in range(5)])
    features, targets, edge_index, feeder, n_nodes = stack_same_feeder(
        dataset, np.array([0, 2, 4], dtype=np.int64), torch.device("cpu")
    )
    assert tuple(features.shape) == (3, 4, 9)
    assert tuple(targets.shape) == (3,)
    assert edge_index.shape[0] == 2
    assert feeder == "IEEE34"
    assert n_nodes == 4


def test_stack_same_feeder_rejects_mixed_feeders() -> None:
    small = _toy_cache("IEEE34", 4, 2)
    large = _toy_cache("EPRIckt5", 6, 2)
    dataset = ScenarioGraphDataset.from_parts(
        {("IEEE34", "SLG"): small, ("EPRIckt5", "SLG"): large},
        [("IEEE34", "SLG", 0), ("EPRIckt5", "SLG", 0)],
    )
    with pytest.raises(ValueError, match="mixed feeders"):
        stack_same_feeder(dataset, np.array([0, 1], dtype=np.int64), torch.device("cpu"))


def test_feeder_chunks_never_mix_feeders() -> None:
    small = _toy_cache("IEEE34", 4, 5)
    large = _toy_cache("EPRIckt5", 8, 5)
    index = [("IEEE34", "SLG", i) for i in range(5)] + [("EPRIckt5", "SLG", i) for i in range(5)]
    dataset = ScenarioGraphDataset.from_parts(
        {("IEEE34", "SLG"): small, ("EPRIckt5", "SLG"): large},
        index,
    )
    batcher = AdaptiveBatcher(max_batch=3, node_slot_budget=160000, message_steps=8)
    chunks = feeder_chunks(dataset, batcher=batcher, order=np.arange(len(dataset)), training=True)
    for feeder, members in chunks:
        names = {dataset.feeder_of(int(item)) for item in members}
        assert names == {feeder}


def test_oom_halve_persists_and_refuses_to_skip_at_one() -> None:
    batcher = AdaptiveBatcher(max_batch=8, node_slot_budget=10**9, message_steps=1)
    assert batcher.batch_size("ckt5", 10, training=True) == 8
    assert batcher.halve("ckt5", 10, training=True) == 4
    assert batcher.batch_size("ckt5", 10, training=True) == 4
    assert batcher.halve("ckt5", 10, training=True) == 2
    assert batcher.halve("ckt5", 10, training=True) == 1
    with pytest.raises(RuntimeError, match="batch_size=1"):
        batcher.halve("ckt5", 10, training=True)
    snapshot = batcher.snapshot()
    assert snapshot["ckt5|T1|train"] == 1
