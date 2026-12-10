"""Smoke spec must not leak DISCOp21 into train. Same-feeder B>=1 is allowed."""

from __future__ import annotations

from pathlib import Path

import pytest

from training.config import ProbeSpec, SmokeSpec, TrainConfig, train_config_from_mapping


def _payload() -> dict:
    return {
        "workspace_root": ".",
        "protocol": "configs/protocol.yaml",
        "outputs": {"reports_dir": "reports/step04_train"},
        "device": "auto",
        "seed": 0,
        "batch_size_scenarios": 1,
        "graph_library": "pyg",
        "optimizer": {"lr": 0.001},
        "probe": {"name": "harness_probe", "hidden_dim": 32, "n_layers": 1, "dropout": 0.0, "in_channels": 9},
        "smoke": {
            "train_feeders": ["IEEE34", "IEEE123"],
            "eval_feeders": ["DISCOp21"],
            "loader_check_feeders": ["IEEE37"],
            "fault_types": ["SLG"],
            "scaler": "as_released",
            "max_nodes": 200,
            "max_epochs": 2,
            "max_train_scenarios": 128,
            "max_eval_scenarios": 64,
        },
    }


def test_holdout_excludes_discop21_from_smoke_train() -> None:
    config = train_config_from_mapping(_payload(), repo_root=Path("/tmp"))
    assert "DISCOp21" not in config.smoke.train_feeders
    assert config.smoke.eval_feeders == ("DISCOp21",)


def test_rejects_discop21_in_train_feeders() -> None:
    with pytest.raises(ValueError, match="DISCOp21"):
        SmokeSpec(
            train_feeders=("DISCOp21",),
            eval_feeders=("IEEE34",),
            loader_check_feeders=(),
            fault_types=("SLG",),
            scaler="as_released",
            max_nodes=200,
            max_epochs=1,
            max_train_scenarios=8,
            max_eval_scenarios=8,
        )


def test_accepts_same_feeder_batch_above_one() -> None:
    probe = ProbeSpec(name="harness_probe", hidden_dim=32, n_layers=1, dropout=0.0, in_channels=9)
    smoke = SmokeSpec(
        train_feeders=("IEEE34",),
        eval_feeders=("DISCOp21",),
        loader_check_feeders=(),
        fault_types=("SLG",),
        scaler="as_released",
        max_nodes=200,
        max_epochs=1,
        max_train_scenarios=8,
        max_eval_scenarios=8,
    )
    config = TrainConfig(
        workspace_root=Path("."),
        protocol_path=Path("configs/protocol.yaml"),
        reports_dir=Path("reports/step04_train"),
        device_spec="cpu",
        seed=0,
        batch_size_scenarios=32,
        node_slot_budget=160000,
        eval_batch_multiplier=2,
        graph_library="pyg",
        learning_rate=1e-3,
        probe=probe,
        smoke=smoke,
    )
    assert config.batch_size_scenarios == 32
    assert config.node_slot_budget == 160000
    with pytest.raises(ValueError, match="batch_size_scenarios"):
        TrainConfig(
            workspace_root=Path("."),
            protocol_path=Path("configs/protocol.yaml"),
            reports_dir=Path("reports/step04_train"),
            device_spec="cpu",
            seed=0,
            batch_size_scenarios=0,
            node_slot_budget=160000,
            eval_batch_multiplier=2,
            graph_library="pyg",
            learning_rate=1e-3,
            probe=probe,
            smoke=smoke,
        )


def test_mapping_loads_node_slot_budget() -> None:
    payload = _payload()
    payload["batch_size_scenarios"] = 32
    payload["node_slot_budget"] = 160000
    payload["eval_batch_multiplier"] = 2
    config = train_config_from_mapping(payload, repo_root=Path("/tmp"))
    assert config.batch_size_scenarios == 32
    assert config.node_slot_budget == 160000
    assert config.eval_batch_multiplier == 2
