"""Chen Table 2 leak guards and citation fields in the training harness."""

from __future__ import annotations

from pathlib import Path

import pytest

from training.experiment import experiment_from_mapping
from training.run import _assert_no_test_leak, _citation_for, _is_chen_table2


def test_assert_no_test_leak_blocks_any_holdout() -> None:
    _assert_no_test_leak({"IEEE123", "IEEE34"}, ("DISCOp21",), where="train")
    with pytest.raises(ValueError, match="EPRIckt24"):
        _assert_no_test_leak({"IEEE123", "EPRIckt24"}, ("EPRIckt24",), where="train")
    with pytest.raises(ValueError, match="DISCOp21"):
        _assert_no_test_leak({"DISCOp21"}, ("DISCOp21",), where="val")


def test_chen_table2_flag_and_row_citations() -> None:
    row3 = experiment_from_mapping(
        {
            "model_id": "b1_ggnn",
            "split": "unseen_feeder_ggnn",
            "train": True,
            "protocol": "chen_table2_row3_attempt",
            "epochs": 20,
            "lr": 0.001,
            "hidden_dim": 32,
            "message_steps": 8,
            "n_estimators": 100,
            "negative_ratio": "all",
            "n_jobs": 1,
            "in_channels": 9,
            "dropout": 0.0,
        },
        source_path=Path("b1_chen_ggnn.yaml"),
    )
    row4 = experiment_from_mapping(
        {
            "model_id": "b1_ggnn",
            "split": "size_transfer",
            "train": True,
            "protocol": "chen_table2_row4_attempt",
            "epochs": 20,
            "lr": 0.001,
            "hidden_dim": 32,
            "message_steps": 8,
            "n_estimators": 100,
            "negative_ratio": "all",
            "n_jobs": 1,
            "in_channels": 9,
            "dropout": 0.0,
        },
        source_path=Path("b1_chen_ggnn_size.yaml"),
    )
    smoke = experiment_from_mapping(
        {
            "model_id": "b1_ggnn",
            "split": "unseen_feeder_ggnn",
            "train": False,
            "protocol": "p4rest_t8_e10",
            "epochs": 10,
            "lr": 0.001,
            "hidden_dim": 32,
            "message_steps": 8,
            "n_estimators": 100,
            "negative_ratio": 16,
            "n_jobs": 1,
            "in_channels": 9,
            "dropout": 0.0,
        },
        source_path=Path("b1_ggnn.yaml"),
    )
    assert _is_chen_table2(row3) is True
    assert _is_chen_table2(row4) is True
    assert _is_chen_table2(smoke) is False
    assert _citation_for("unseen_feeder_ggnn")["ggnn_top1"] == 0.4402
    assert _citation_for("unseen_feeder_ggnn")["ggnn_wbe"] == 0.19
    assert _citation_for("size_transfer")["ggnn_top1"] == 0.4581
    assert _citation_for("size_transfer")["ggnn_wbe"] == 0.17
