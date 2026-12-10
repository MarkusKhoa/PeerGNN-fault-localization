"""Lazy ScenarioGraphDataset allows EPRI-sized graphs and same-feeder batches."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from data.graphs import FeederGraph, all_pairs_hops, as_undirected_binary
from data.loaders import ScenarioBatch
from training.dataset import FeederCache, ScenarioGraphDataset, split_train_val
from training.graphs_pyg import edge_index_from_undirected, scenario_to_data
from training.loop import require_single_scenario_batch


def test_getitem_allows_n_nodes_above_200() -> None:
    n_nodes = 201
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    binary = as_undirected_binary(adjacency)
    hops = all_pairs_hops(binary)
    batch = ScenarioBatch(
        feeder="EPRIckt5",
        fault_type="SLG",
        features=np.zeros((1, n_nodes, 9), dtype=np.float32),
        targets=np.array([0], dtype=np.int64),
        feeder_index=np.zeros(1, dtype=np.int64),
        source_path=Path("EPRIckt5_SLG.pt"),
    )
    cache = FeederCache(
        batch=batch,
        graph=FeederGraph(
            name="EPRIckt5",
            n_nodes=n_nodes,
            adjacency_undirected=binary.astype(np.float32),
            hops=hops,
            diameter=n_nodes - 1,
        ),
        edge_index=edge_index_from_undirected(adjacency),
    )
    dataset = ScenarioGraphDataset.from_parts({("EPRIckt5", "SLG"): cache}, [("EPRIckt5", "SLG", 0)])
    graph = dataset[0]
    assert graph.n_nodes == 201
    assert graph.x.shape == (201, 9)


def test_scenario_to_data_uncapped_allows_large_graphs() -> None:
    n_nodes = 201
    adjacency = np.eye(n_nodes, dtype=np.float32)
    graph = scenario_to_data(
        np.zeros((n_nodes, 9), dtype=np.float32),
        0,
        edge_index_from_undirected(adjacency),
        feeder="EPRIckt5",
        fault_type="SLG",
        max_nodes=None,
    )
    assert graph.n_nodes == 201


def test_batch_size_zero_raises() -> None:
    require_single_scenario_batch(32)
    with pytest.raises(ValueError, match="batch_size_scenarios"):
        require_single_scenario_batch(0)


def _toy_cache(feeder: str, n_nodes: int, n_scenarios: int) -> FeederCache:
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    binary = as_undirected_binary(adjacency)
    hops = all_pairs_hops(binary)
    batch = ScenarioBatch(
        feeder=feeder,
        fault_type="SLG",
        features=np.zeros((n_scenarios, n_nodes, 9), dtype=np.float32),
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


def test_split_train_val_is_disjoint_and_shares_caches() -> None:
    cache = _toy_cache("IEEE34", 4, 10)
    dataset = ScenarioGraphDataset.from_parts({("IEEE34", "SLG"): cache}, [("IEEE34", "SLG", i) for i in range(10)])
    train, val = split_train_val(dataset, fraction=0.2, seed=42)
    assert len(train) + len(val) == 10
    assert len(val) == 2
    assert not set(train._index) & set(val._index)
    assert train._caches is dataset._caches  # noqa: SLF001
    assert val._caches is dataset._caches  # noqa: SLF001
    assert "DISCOp21" not in train.feeders()
    assert "DISCOp21" not in val.feeders()


def test_split_train_val_rejects_discop21() -> None:
    cache = _toy_cache("DISCOp21", 4, 5)
    dataset = ScenarioGraphDataset.from_parts({("DISCOp21", "SLG"): cache}, [("DISCOp21", "SLG", i) for i in range(5)])
    with pytest.raises(ValueError, match="DISCOp21"):
        split_train_val(dataset, fraction=0.2, seed=42)


def _toy_dataset_with_targets(feeders: dict[str, np.ndarray]) -> ScenarioGraphDataset:
    caches: dict[tuple[str, str], FeederCache] = {}
    index: list[tuple[str, str, int]] = []
    for feeder, targets in feeders.items():
        cache = _toy_cache(feeder, 8, targets.size)
        caches[(feeder, "SLG")] = FeederCache(
            batch=replace(cache.batch, targets=targets.astype(np.int64)), graph=cache.graph, edge_index=cache.edge_index
        )
        index.extend((feeder, "SLG", i) for i in range(targets.size))
    return ScenarioGraphDataset.from_parts(caches, index)


def _targets_of(dataset: ScenarioGraphDataset) -> set[tuple[str, int]]:
    out = set()
    for i in range(len(dataset)):
        feeder, fault, local = dataset.record(i)
        out.add((feeder, int(dataset.feeder_cache(feeder, fault).batch.targets[local])))
    return out


def test_location_split_never_shares_a_fault_node() -> None:
    rng = np.random.default_rng(0)
    dataset = _toy_dataset_with_targets({"IEEE34": rng.integers(0, 8, 60), "IEEE123": rng.integers(0, 8, 40)})
    for seed in (42, 123, 456):
        train, val = split_train_val(dataset, fraction=0.25, seed=seed, mode="location")
        assert len(train) + len(val) == len(dataset)
        assert not _targets_of(train) & _targets_of(val)
        assert val.feeders() == {"IEEE34", "IEEE123"}  # every feeder keeps some held-out locations


def test_scenario_split_unchanged_by_new_modes() -> None:
    cache = _toy_cache("IEEE34", 4, 10)
    dataset = ScenarioGraphDataset.from_parts({("IEEE34", "SLG"): cache}, [("IEEE34", "SLG", i) for i in range(10)])
    _train, val = split_train_val(dataset, fraction=0.2, seed=42)
    order = np.random.default_rng(42).permutation(10)
    assert [val.record(i)[2] for i in range(len(val))] == [int(item) for item in order[:2]]


def test_feeder_split_holds_out_whole_feeders() -> None:
    rng = np.random.default_rng(1)
    dataset = _toy_dataset_with_targets({"IEEE34": rng.integers(0, 8, 30), "IEEE123": rng.integers(0, 8, 20)})
    train, val = split_train_val(dataset, fraction=0.2, seed=42, mode="feeder", val_feeders=("IEEE123",))
    assert train.feeders() == {"IEEE34"}
    assert val.feeders() == {"IEEE123"}
    assert len(val) == 20
    with pytest.raises(ValueError, match="not in the training pool"):
        split_train_val(dataset, fraction=0.2, seed=42, mode="feeder", val_feeders=("EPRIckt24",))


def test_split_train_val_rejects_any_test_feeder() -> None:
    cache = _toy_cache("EPRIckt24", 4, 5)
    dataset = ScenarioGraphDataset.from_parts({("EPRIckt24", "SLG"): cache}, [("EPRIckt24", "SLG", i) for i in range(5)])
    with pytest.raises(ValueError, match="EPRIckt24"):
        split_train_val(dataset, fraction=0.2, seed=42, forbidden_feeders=("EPRIckt24",))
