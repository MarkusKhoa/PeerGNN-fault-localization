"""Chen hold-out splits must not leak the test feeder into train."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from data.splits import SplitSpec, holdout_is_disjoint, load_split_specs, spec_from_mapping

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_holdout_excludes_discop21_from_train() -> None:
    spec = SplitSpec(
        name="unseen_feeder",
        train_feeders=("IEEE123", "IEEE34", "EPRIckt5", "DISCOp23"),
        test_feeders=("DISCOp21",),
        fault_types=("SLG",),
    )
    assert holdout_is_disjoint(spec)
    assert "DISCOp21" not in spec.train_feeders
    assert spec.test_feeders == ("DISCOp21",)


def test_rejects_overlapping_train_and_test_feeders() -> None:
    with pytest.raises(ValueError, match="overlap"):
        SplitSpec(
            name="bad",
            train_feeders=("DISCOp21", "IEEE123"),
            test_feeders=("DISCOp21",),
            fault_types=("SLG",),
        )


def test_ggnn_row_adds_ieeelv_and_still_holds_out_discop21() -> None:
    payload = {
        "train_feeders": ["IEEE123", "IEEE34", "EPRIckt5", "DISCOp23"],
        "train_feeders_ggnn_row": ["IEEE123", "IEEE34", "EPRIckt5", "DISCOp23", "IEEElv"],
        "test_feeders": ["DISCOp21"],
        "fault_types": ["SLG"],
        "description": "rows 2-3",
    }
    spec = spec_from_mapping("unseen_feeder", payload, ggnn_row=True)
    assert "IEEElv" in spec.train_feeders
    assert "DISCOp21" not in spec.train_feeders


def test_load_split_specs_from_protocol_mapping() -> None:
    protocol = {
        "splits": {
            "unseen_feeder": {
                "train_feeders": ["IEEE123", "IEEE34", "EPRIckt5", "DISCOp23"],
                "train_feeders_ggnn_row": ["IEEE123", "IEEE34", "EPRIckt5", "DISCOp23", "IEEElv"],
                "test_feeders": ["DISCOp21"],
                "fault_types": ["SLG"],
            },
            "size_transfer": {
                "train_feeders": ["IEEE123", "IEEE34", "EPRIckt5", "DISCOp23"],
                "test_feeders": ["EPRIckt24"],
                "fault_types": ["SLG"],
            },
        }
    }
    specs = load_split_specs(protocol)
    assert [item.name for item in specs] == ["unseen_feeder", "unseen_feeder_ggnn", "size_transfer"]
    assert specs[2].test_feeders == ("EPRIckt24",)


def test_protocol_yaml_holdout_excludes_discop21_from_train() -> None:
    protocol_path = REPO_ROOT / "configs" / "protocol.yaml"
    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    specs = load_split_specs(protocol)
    unseen = next(item for item in specs if item.name == "unseen_feeder")
    assert "DISCOp21" not in unseen.train_feeders
    assert unseen.test_feeders == ("DISCOp21",)
    assert unseen.fault_types == ("SLG",)


def test_fault_transfer_splits_match_chen_rows_6_to_9() -> None:
    from data.splits import FAULT_TRANSFER_SPLITS, split_spec_by_name

    protocol = yaml.safe_load((REPO_ROOT / "configs" / "protocol.yaml").read_text(encoding="utf-8"))
    expected = {
        "fault_slg_to_llg": (("SLG",), ("LLG",)),
        "fault_ll_to_llg": (("LL",), ("LLG",)),
        "fault_lll_to_llg": (("LLL",), ("LLG",)),
        "fault_llg_to_lll": (("LLG",), ("LLL",)),
    }
    assert set(FAULT_TRANSFER_SPLITS) == set(expected)
    for name, (train_types, test_types) in expected.items():
        spec = split_spec_by_name(protocol, name)
        assert spec.fault_types_for("train") == train_types
        assert spec.fault_types_for("test") == test_types
        assert spec.train_feeders == ("IEEE123", "IEEE34", "EPRIckt5", "DISCOp23")
        assert spec.test_feeders == ("EPRIckt24",)
    # the SLG-only splits load the same fault type for both roles
    row3 = split_spec_by_name(protocol, "unseen_feeder_ggnn")
    assert row3.fault_types_for("train") == row3.fault_types_for("test") == ("SLG",)
    # the Step 3 protocol report still sees only the three original splits
    assert [s.name for s in load_split_specs(protocol)] == ["unseen_feeder", "unseen_feeder_ggnn", "size_transfer"]
