"""Tests for eval/diagnostics.py and the hard check in eval/rescore.py, on a tiny path graph."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from data.graphs import FeederGraph, all_pairs_hops, as_undirected_binary
from data.loaders import ScenarioBatch
from eval import diagnostics
from eval.rescore import check_against_summary
from models.baselines.ggnn import ChenGgnn
from models.proposed.sweep_gnn import SweepGnn
from training.dataset import FeederCache, ScenarioGraphDataset
from training.graphs_pyg import edge_index_from_undirected
from training.seeds import seed_everything


def _path_dataset(n_nodes: int = 6, n_scenarios: int = 8) -> ScenarioGraphDataset:
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    binary = as_undirected_binary(adjacency)
    hops = all_pairs_hops(binary)
    features = np.random.default_rng(0).random((n_scenarios, n_nodes, 9)).astype(np.float32)
    features[:, :, 8] = np.resize(np.array([4, 0, 2, 5, 2, 0], dtype=np.float32), n_nodes)
    batch = ScenarioBatch(
        feeder="path",
        fault_type="SLG",
        features=features,
        targets=np.arange(n_scenarios, dtype=np.int64) % n_nodes,
        feeder_index=np.zeros(n_scenarios, dtype=np.int64),
        source_path=Path("path_SLG.pt"),
    )
    cache = FeederCache(
        batch=batch,
        graph=FeederGraph(
            name="path", n_nodes=n_nodes, adjacency_undirected=binary.astype(np.float32), hops=hops, diameter=n_nodes - 1
        ),
        edge_index=edge_index_from_undirected(adjacency),
    )
    return ScenarioGraphDataset.from_parts({("path", "SLG"): cache}, [("path", "SLG", i) for i in range(n_scenarios)])


def test_sensitivity_profile_covers_every_hop_and_shares_are_valid() -> None:
    seed_everything(0)
    dataset = _path_dataset()
    frame = diagnostics.sensitivity_profile(
        ChenGgnn(in_channels=9, hidden_dim=8, message_steps=3), dataset, torch.device("cpu"), n_scenarios=8
    )
    assert frame["hop"].min() == 0 and frame["hop"].max() >= 3
    assert (frame["mean_share_per_node"] >= 0).all() and (frame["mean_share_per_node"] <= 1).all()
    assert frame.attrs["scenarios_used"] > 0


def test_a_two_step_model_has_no_influence_beyond_two_hops() -> None:
    seed_everything(0)
    dataset = _path_dataset(n_nodes=9, n_scenarios=9)
    frame = diagnostics.sensitivity_profile(
        ChenGgnn(in_channels=9, hidden_dim=8, message_steps=2), dataset, torch.device("cpu"), n_scenarios=9
    )
    far = frame[frame["hop"] > 2]
    assert far["mean_share_per_node"].max() < 1e-9  # a 2-step GNN cannot see 3 or more hops away


def test_the_sweep_model_has_influence_far_away() -> None:
    seed_everything(0)
    dataset = _path_dataset(n_nodes=9, n_scenarios=9)
    frame = diagnostics.sensitivity_profile(SweepGnn(), dataset, torch.device("cpu"), n_scenarios=9)
    assert frame[frame["hop"] > 2]["mean_share_per_node"].max() > 0.0


def test_accuracy_by_group_counts_and_means() -> None:
    rows = [
        {"true_depth": 1, "true_type": 2, "top1": 1, "hop_error": 0},
        {"true_depth": 2, "true_type": 2, "top1": 0, "hop_error": 2},
        {"true_depth": 7, "true_type": 5, "top1": 0, "hop_error": 4},
    ]
    by_type = diagnostics.accuracy_by_group(rows, "true_type").set_index("group")
    assert by_type.loc[2, "n"] == 2 and by_type.loc[2, "top1"] == 0.5 and by_type.loc[2, "hop_error"] == 1.0
    by_depth = diagnostics.accuracy_by_group(pd.DataFrame(rows), "true_depth", bins=[0, 5, np.inf])
    assert by_depth["n"].tolist() == [2, 1]
    assert by_depth["group"].astype(str).tolist() == ["0 to 4", "5+"]


def test_sweep_type_tables_shapes_and_untyped_rejection() -> None:
    embedding, table = diagnostics.sweep_type_tables(SweepGnn())
    assert embedding.shape == (11, 20)
    assert len(table) == 22 and set(table["direction"]) == {"up", "down"}
    assert (table["correction"] >= 0).all()
    with pytest.raises(ValueError):
        diagnostics.sweep_type_tables(SweepGnn(typed=False))


def test_check_against_summary_accepts_a_match_and_rejects_a_mismatch() -> None:
    model = SimpleNamespace(stem="x", seed=1, metrics={"top1": 0.5})
    rows = [{"top1": 1}, {"top1": 0}]
    assert check_against_summary(rows, model) == pytest.approx(0.0)
    with pytest.raises(RuntimeError, match="differs"):
        check_against_summary([{"top1": 1}, {"top1": 1}], model)


def test_training_curves_pairs_each_run_with_its_result_line(tmp_path: Path) -> None:
    log = tmp_path / "train.log"
    log.write_text(
        "\n".join(
            [
                "2026 INFO m epoch=1 train_loss=4.0000 ms/graph=1",
                "2026 INFO m epoch=1 val_loss=2.0000",
                "2026 INFO m epoch=2 train_loss=1.5000 ms/graph=1",
                "2026 INFO m epoch=2 val_loss=1.4000",
                "2026 INFO wrote /x/reports/step04_train/RUN/sweep_gnn/seed_42 top1=0.4",
                "2026 INFO m epoch=1 train_loss=3.0000 ms/graph=1",  # an unfinished grid trial, then a real run
                "2026 INFO m epoch=1 val_loss=1.9000",
                "2026 INFO m epoch=1 train_loss=5.0000 ms/graph=1",
                "2026 INFO m epoch=1 val_loss=2.5000",
                "2026 INFO wrote /x/reports/step04_train/RUN/sweep_gnn_long/seed_123 top1=0.2",
            ]
        )
    )
    curves = diagnostics.training_curves(log)
    assert set(curves) == {("sweep_gnn", 42), ("sweep_gnn_long", 123)}
    first = curves[("sweep_gnn", 42)]
    assert first["epoch"].tolist() == [1, 2] and first["val_loss"].tolist() == [2.0, 1.4]
    assert curves[("sweep_gnn_long", 123)]["train_loss"].tolist() == [5.0]


def _rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scenario": [0, 1, 2, 3],
            "true_type": [2, 2, 5, 5],
            "pred_type": [2, 0, 5, 2],
            "hop_error": [0, 1, 0, 4],
            "top1": [1.0, 0.0, 1.0, 0.0],
        }
    )


def test_type_confusion_rows_sum_to_one() -> None:
    matrix = diagnostics.type_confusion(_rows(), types=[0, 2, 5])
    assert matrix.loc[2].tolist() == [0.5, 0.5, 0.0]
    assert matrix.loc[5].tolist() == [0.0, 0.5, 0.5]
    assert np.isnan(matrix.loc[0]).all()  # no fault on type 0 in this sample


def test_hop_error_cdf_is_monotone_and_reaches_one() -> None:
    cdf = diagnostics.hop_error_cdf(_rows(), max_hop=5)
    assert cdf["share"].tolist() == [0.5, 0.75, 0.75, 0.75, 1.0, 1.0]


def test_paired_correctness_counts_and_oracle() -> None:
    a = _rows()
    b = _rows().assign(top1=[1.0, 1.0, 0.0, 0.0])
    out = diagnostics.paired_correctness(a, b)
    assert (out["both"], out["only_a"], out["only_b"], out["neither"]) == (1, 1, 1, 1)
    assert out["oracle_top1"] == 0.75 and out["top1_a"] == 0.5
    with pytest.raises(ValueError):
        diagnostics.paired_correctness(a, b.iloc[:2])


def test_signal_contrast_is_high_when_only_the_true_node_changes() -> None:
    dataset = _path_dataset(n_nodes=8, n_scenarios=6)
    for cache in dataset._caches.values():
        features = np.zeros_like(cache.batch.features)
        for i, target in enumerate(cache.batch.targets):
            features[i, int(target), 0] = 1.0  # only the true node's fault channel differs from its prefault channel
        cache.batch.features[:] = features
    table = diagnostics.signal_contrast(dataset, n_scenarios=6, seed=0)
    row = table.iloc[0]
    assert row["true"] > 0.0 and row["hop5plus"] == 0.0 and row["hop1"] == 0.0
