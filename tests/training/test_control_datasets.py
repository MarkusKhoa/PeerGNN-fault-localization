"""Negative-control transforms: shuffled training labels and structure-only features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from data.graphs import FeederGraph, all_pairs_hops, as_undirected_binary
from data.loaders import ScenarioBatch
from training.dataset import FeederCache, ScenarioGraphDataset
from training.experiment import experiment_from_mapping
from training.graphs_pyg import edge_index_from_undirected

N_NODES = 6
N_SCENARIOS = 20


def _cache(feeder: str, seed: int) -> FeederCache:
    rng = np.random.default_rng(seed)
    adjacency = np.zeros((N_NODES, N_NODES), dtype=np.float32)
    for node in range(N_NODES - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    binary = as_undirected_binary(adjacency)
    features = rng.random((N_SCENARIOS, N_NODES, 9)).astype(np.float32)
    features[..., 8] = np.arange(N_NODES) % 3  # node types
    batch = ScenarioBatch(
        feeder=feeder,
        fault_type="SLG",
        features=features,
        targets=(np.arange(N_SCENARIOS) % N_NODES).astype(np.int64),
        feeder_index=np.zeros(N_SCENARIOS, dtype=np.int64),
        source_path=Path(f"{feeder}_SLG.pt"),
    )
    graph = FeederGraph(name=feeder, n_nodes=N_NODES, adjacency_undirected=binary.astype(np.float32),
                        hops=all_pairs_hops(binary), diameter=N_NODES - 1)
    return FeederCache(batch=batch, graph=graph, edge_index=edge_index_from_undirected(adjacency))


def _dataset(positions: range | None = None) -> ScenarioGraphDataset:
    caches = {("A", "SLG"): _cache("A", 1), ("B", "SLG"): _cache("B", 2)}
    chosen = positions if positions is not None else range(N_SCENARIOS)
    index = [(feeder, "SLG", i) for feeder in ("A", "B") for i in chosen]
    return ScenarioGraphDataset.from_parts(caches, index)


def _targets(dataset: ScenarioGraphDataset, feeder: str) -> np.ndarray:
    return np.asarray(dataset.feeder_cache(feeder, "SLG").batch.targets)


def test_shuffle_keeps_the_label_multiset_per_feeder_and_changes_the_order() -> None:
    original = _dataset()
    shuffled = original.with_shuffled_targets(seed=7)
    for feeder in ("A", "B"):
        assert sorted(_targets(shuffled, feeder)) == sorted(_targets(original, feeder))
        assert not np.array_equal(_targets(shuffled, feeder), _targets(original, feeder))


def test_shuffle_does_not_touch_features_or_the_source_dataset() -> None:
    original = _dataset()
    before = _targets(original, "A").copy()
    shuffled = original.with_shuffled_targets(seed=7)
    assert np.array_equal(_targets(original, "A"), before)
    assert np.array_equal(shuffled.feeder_cache("A", "SLG").batch.features, original.feeder_cache("A", "SLG").batch.features)
    assert len(shuffled) == len(original)


def test_shuffle_is_deterministic_per_seed_and_differs_across_seeds() -> None:
    a1 = _targets(_dataset().with_shuffled_targets(seed=1), "A")
    a2 = _targets(_dataset().with_shuffled_targets(seed=1), "A")
    b = _targets(_dataset().with_shuffled_targets(seed=2), "A")
    assert np.array_equal(a1, a2)
    assert not np.array_equal(a1, b)


def test_shuffle_only_moves_labels_of_scenarios_in_the_dataset() -> None:
    original = _dataset(positions=range(0, 10))  # scenarios 10..19 are cached but not in the dataset
    shuffled = original.with_shuffled_targets(seed=3)
    assert np.array_equal(_targets(shuffled, "A")[10:], _targets(original, "A")[10:])
    assert sorted(_targets(shuffled, "A")[:10]) == sorted(_targets(original, "A")[:10])


def test_structure_only_zeroes_the_electrical_channels_and_keeps_everything_else() -> None:
    original = _dataset()
    stripped = original.with_signal_removed()
    new = stripped.feeder_cache("A", "SLG").batch
    old = original.feeder_cache("A", "SLG").batch
    assert np.all(new.features[..., :8] == 0.0)
    assert np.array_equal(new.features[..., 8], old.features[..., 8])
    assert np.array_equal(new.targets, old.targets)
    assert not np.all(old.features[..., :8] == 0.0)  # the source dataset is untouched
    assert np.array_equal(stripped.feeder_cache("A", "SLG").edge_index, original.feeder_cache("A", "SLG").edge_index)


def test_with_node_types_replaces_only_the_type_channel_of_the_listed_feeder() -> None:
    original = _dataset()
    new_types = np.array([5, 5, 5, 0, 0, 0])
    changed = original.with_node_types({"A": new_types})
    batch_a = changed.feeder_cache("A", "SLG").batch
    assert np.all(batch_a.features[..., 8] == new_types[None, :])
    assert np.array_equal(batch_a.features[..., :8], original.feeder_cache("A", "SLG").batch.features[..., :8])
    assert np.array_equal(changed.feeder_cache("B", "SLG").batch.features, original.feeder_cache("B", "SLG").batch.features)
    assert np.all(original.feeder_cache("A", "SLG").batch.features[..., 8] == np.arange(N_NODES) % 3)  # source untouched


def test_controls_compose_and_graphs_still_load() -> None:
    both = _dataset().with_signal_removed().with_shuffled_targets(seed=5)
    graph = both[0]
    assert graph.x.shape == (N_NODES, 9)
    assert float(graph.x[:, :8].abs().sum()) == 0.0


def test_experiment_yaml_accepts_the_control_keys_and_still_rejects_unknown_ones() -> None:
    base = {"model_id": "contrast_gnn", "split": "unseen_feeder", "shuffle_labels": True, "structure_only": True}
    spec = experiment_from_mapping(base, source_path=Path("x.yaml"))
    assert spec.shuffle_labels and spec.structure_only
    plain = experiment_from_mapping({"model_id": "contrast_gnn", "split": "unseen_feeder"}, source_path=Path("x.yaml"))
    assert not plain.shuffle_labels and not plain.structure_only
    with pytest.raises(ValueError, match="unknown experiment keys"):
        experiment_from_mapping({**base, "shufle_labels": True}, source_path=Path("x.yaml"))
