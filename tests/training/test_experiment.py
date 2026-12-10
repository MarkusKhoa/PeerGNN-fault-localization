"""Experiment YAML: known ids, skip train:false, reject unknown model_id."""

from __future__ import annotations

from pathlib import Path

import pytest

from training.experiment import (
    experiment_from_mapping,
    load_experiments_dir,
    select_runnable_experiments,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _payload(**overrides):
    base = {
        "model_id": "b0_random_forest",
        "split": "unseen_feeder",
        "train": True,
        "epochs": 1,
        "lr": 0.001,
        "hidden_dim": 32,
        "message_steps": 8,
        "n_estimators": 100,
        "negative_ratio": 16,
        "n_jobs": -1,
        "in_channels": 9,
        "dropout": 0.0,
    }
    base.update(overrides)
    return base


def test_unknown_model_id_raises() -> None:
    with pytest.raises(ValueError, match="unknown model_id"):
        experiment_from_mapping(_payload(model_id="b99_unknown"), source_path=Path("x.yaml"))


def test_train_false_is_skipped() -> None:
    enabled = experiment_from_mapping(_payload(train=True), source_path=Path("b0.yaml"))
    disabled = experiment_from_mapping(
        _payload(model_id="b2_gcn", train=False),
        source_path=Path("b2.yaml"),
    )
    chosen = select_runnable_experiments([enabled, disabled], include_disabled=False)
    assert [item.model_id for item in chosen] == ["b0_random_forest"]
    forced = select_runnable_experiments([enabled, disabled], include_disabled=True)
    assert [item.model_id for item in forced] == ["b0_random_forest", "b2_gcn"]


def test_all_disabled_raises() -> None:
    disabled = experiment_from_mapping(
        _payload(model_id="b2_gcn", train=False),
        source_path=Path("b2.yaml"),
    )
    with pytest.raises(ValueError, match="train: true"):
        select_runnable_experiments([disabled], include_disabled=False)


def test_experiments_dir_loads_b0_through_b6() -> None:
    specs = load_experiments_dir(REPO_ROOT / "configs" / "experiments")
    stems = [item.source_path.stem for item in specs]
    assert "b0_chen_rf" in stems
    assert "b1_chen_ggnn" in stems
    assert "b1_chen_ggnn_size" in stems
    assert "b0_random_forest" in stems
    assert "b1_ggnn" in stems
    ids = {item.model_id for item in specs}
    assert ids == {
        "b0_random_forest",
        "b1_ggnn",
        "b2_gcn",
        "b3_gat",
        "b4_sage",
        "b5_type_gnn",
        "b6_hierarchical_gat",
        "b7_deep_gcn",
        "sweep_gnn",
        "contrast_gnn",
        "peer_rerank",
        "edge_cut_trim",
        "edge_cut_sum",
    }
    runnable = select_runnable_experiments(specs)
    assert [item.source_path.stem for item in runnable] == [
        "b0_chen_rf",
        "b1_chen_ggnn",
        "b1_chen_ggnn_size",
        "sweep_gnn",
        "sweep_gnn_long",
        "sweep_gnn_size",
    ]
    direct = next(item for item in specs if item.source_path.stem == "sweep_gnn_direct")
    assert direct.direct is True and direct.train is False
    p4rest = [item for item in specs if item.source_path.stem in {"b0_random_forest", "b1_ggnn"}]
    assert all(not item.train for item in p4rest)
    chen_rf = next(item for item in specs if item.source_path.stem == "b0_chen_rf")
    chen_ggnn = next(item for item in specs if item.source_path.stem == "b1_chen_ggnn")
    chen_size = next(item for item in specs if item.source_path.stem == "b1_chen_ggnn_size")
    assert chen_rf.split == "unseen_feeder"
    assert chen_ggnn.split == "unseen_feeder_ggnn"
    assert chen_size.split == "size_transfer"
    assert chen_size.train is True
    assert chen_ggnn.protocol.startswith("chen_table2")
    assert chen_size.protocol.startswith("chen_table2")
    assert chen_rf.negative_ratio is None
    assert chen_rf.seeds == (42, 123, 456)
    assert chen_ggnn.seeds == (42, 123, 456)
    assert chen_size.seeds == (42, 123, 456)
