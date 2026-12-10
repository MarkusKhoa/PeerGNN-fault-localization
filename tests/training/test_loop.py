"""Train/eval loop on a 4-node path using locked hop metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from data.graphs import all_pairs_hops, as_undirected_binary
from training.graphs_pyg import edge_index_from_undirected, scenario_to_data
from training.loop import evaluate, require_positive_batch_size, require_single_scenario_batch, train_one_epoch
from training.probe import HarnessProbe
from training.seeds import seed_everything


def _path_graph(target: int):
    adjacency = np.zeros((4, 4), dtype=np.float32)
    for node in range(3):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    features = np.eye(4, 9, dtype=np.float32)
    return adjacency, scenario_to_data(
        features,
        target,
        edge_index_from_undirected(adjacency),
        feeder="path4",
        fault_type="SLG",
        max_nodes=200,
    )


def test_require_single_scenario_batch() -> None:
    require_single_scenario_batch(1)
    require_single_scenario_batch(32)
    require_positive_batch_size(8)
    with pytest.raises(ValueError, match="batch_size_scenarios"):
        require_single_scenario_batch(0)


def test_one_epoch_and_eval_on_path() -> None:
    seed_everything(0)
    adjacency, graph = _path_graph(target=3)
    hops = all_pairs_hops(as_undirected_binary(adjacency))
    probe = HarnessProbe(in_channels=9, hidden_dim=8)
    optimizer = torch.optim.Adam(probe.parameters(), lr=0.05)
    device = torch.device("cpu")
    loss = train_one_epoch(probe, [graph, graph], optimizer, device)
    assert loss > 0.0
    scores = evaluate(
        probe,
        [graph],
        hops_by_feeder={"path4": hops},
        diameter_by_feeder={"path4": 3},
        device=device,
    )
    assert scores.n_scenarios == 1
    assert 0.0 <= scores.top1 <= 1.0
    assert scores.wbe_hops >= 0.0


def test_batched_same_feeder_epoch() -> None:
    from pathlib import Path

    from data.graphs import FeederGraph
    from data.loaders import ScenarioBatch
    from models.baselines.ggnn import ChenGgnn
    from training.batching import AdaptiveBatcher
    from training.dataset import FeederCache, ScenarioGraphDataset
    from training.graphs_pyg import edge_index_from_undirected as undirected_index

    seed_everything(0)
    n_nodes = 4
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    binary = as_undirected_binary(adjacency)
    hops = all_pairs_hops(binary)
    batch = ScenarioBatch(
        feeder="path4",
        fault_type="SLG",
        features=np.ones((6, n_nodes, 9), dtype=np.float32),
        targets=np.array([0, 1, 2, 3, 1, 0], dtype=np.int64),
        feeder_index=np.zeros(6, dtype=np.int64),
        source_path=Path("path4_SLG.pt"),
    )
    cache = FeederCache(
        batch=batch,
        graph=FeederGraph(
            name="path4",
            n_nodes=n_nodes,
            adjacency_undirected=binary.astype(np.float32),
            hops=hops,
            diameter=3,
        ),
        edge_index=undirected_index(adjacency),
    )
    dataset = ScenarioGraphDataset.from_parts({("path4", "SLG"): cache}, [("path4", "SLG", i) for i in range(6)])
    model = ChenGgnn(in_channels=9, hidden_dim=8, message_steps=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    batcher = AdaptiveBatcher(max_batch=4, node_slot_budget=160000, message_steps=2)
    device = torch.device("cpu")
    loss = train_one_epoch(model, dataset, optimizer, device, batcher=batcher, rng=np.random.default_rng(0))
    assert loss > 0.0
    scores = evaluate(
        model,
        dataset,
        hops_by_feeder={"path4": hops},
        diameter_by_feeder={"path4": 3},
        device=device,
        batcher=batcher,
    )
    assert scores.n_scenarios == 6
    assert 0.0 <= scores.top1 <= 1.0


def test_per_scenario_rows_aggregate_to_the_evaluate_scores() -> None:
    from pathlib import Path

    from data.graphs import FeederGraph
    from data.loaders import ScenarioBatch
    from models.baselines.ggnn import ChenGgnn
    from training.batching import AdaptiveBatcher
    from training.dataset import FeederCache, ScenarioGraphDataset
    from training.graphs_pyg import edge_index_from_undirected as undirected_index
    from training.loop import per_scenario_rows

    seed_everything(0)
    n_nodes = 5
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    binary = as_undirected_binary(adjacency)
    hops = all_pairs_hops(binary)
    features = np.random.default_rng(0).random((7, n_nodes, 9)).astype(np.float32)
    features[:, :, 8] = np.array([4, 0, 2, 5, 2], dtype=np.float32)  # node 0 is the source
    batch = ScenarioBatch(
        feeder="path5",
        fault_type="SLG",
        features=features,
        targets=np.array([0, 1, 2, 3, 4, 2, 3], dtype=np.int64),
        feeder_index=np.zeros(7, dtype=np.int64),
        source_path=Path("path5_SLG.pt"),
    )
    cache = FeederCache(
        batch=batch,
        graph=FeederGraph(
            name="path5", n_nodes=n_nodes, adjacency_undirected=binary.astype(np.float32), hops=hops, diameter=4
        ),
        edge_index=undirected_index(adjacency),
    )
    dataset = ScenarioGraphDataset.from_parts({("path5", "SLG"): cache}, [("path5", "SLG", i) for i in range(7)])
    model = ChenGgnn(in_channels=9, hidden_dim=8, message_steps=2)
    batcher = AdaptiveBatcher(max_batch=3, node_slot_budget=160000, message_steps=2)
    device = torch.device("cpu")
    scores = evaluate(model, dataset, {"path5": hops}, {"path5": 4}, device, batcher=batcher)
    rows = per_scenario_rows(model, dataset, {"path5": hops}, device, batcher=batcher)
    assert len(rows) == 7
    assert sorted(row["scenario"] for row in rows) == list(range(7))
    assert np.mean([row["top1"] for row in rows]) == pytest.approx(scores.top1)
    assert np.mean([row["hop_error"] for row in rows]) == pytest.approx(scores.bbe_hops)
    assert np.mean([row["wbe_hops"] for row in rows]) == pytest.approx(scores.wbe_hops)
    by_scenario = {row["scenario"]: row for row in rows}
    assert by_scenario[4]["target"] == 4 and by_scenario[4]["true_depth"] == 4 and by_scenario[4]["true_type"] == 2
    assert all(row["rank_true"] >= 1 for row in rows)
