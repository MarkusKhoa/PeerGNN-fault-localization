"""Chen Table 2 unseen-feeder and size-transfer split specifications."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class SplitSpec:
    """One inductive split: train feeders, test feeders, fault types."""

    name: str
    train_feeders: tuple[str, ...]
    test_feeders: tuple[str, ...]
    fault_types: tuple[str, ...]
    description: str = ""
    test_fault_types: tuple[str, ...] = ()  # empty: the test feeders use ``fault_types`` too

    def fault_types_for(self, role: str) -> tuple[str, ...]:
        """Fault types loaded for ``role`` ("train" or "test"). Rows 6 to 9 test on a different type."""

        if role == "test" and self.test_fault_types:
            return self.test_fault_types
        return self.fault_types

    def __post_init__(self) -> None:
        if not self.train_feeders:
            raise ValueError(f"{self.name}: train_feeders is empty")
        if not self.test_feeders:
            raise ValueError(f"{self.name}: test_feeders is empty")
        overlap = set(self.train_feeders) & set(self.test_feeders)
        if overlap:
            raise ValueError(f"{self.name}: train/test feeder overlap {sorted(overlap)}")
        if not self.fault_types:
            raise ValueError(f"{self.name}: fault_types is empty")


def spec_from_mapping(name: str, payload: Mapping[str, Any], *, ggnn_row: bool = False) -> SplitSpec:
    """Build a SplitSpec from a protocol.yaml mapping."""

    train_key = "train_feeders_ggnn_row" if ggnn_row and "train_feeders_ggnn_row" in payload else "train_feeders"
    try:
        train_feeders = tuple(payload[train_key])
        test_feeders = tuple(payload["test_feeders"])
        fault_types = tuple(payload["fault_types"])
    except KeyError as exc:
        raise KeyError(f"split {name} missing {exc}") from exc
    return SplitSpec(
        name=f"{name}_ggnn" if ggnn_row else name,
        train_feeders=train_feeders,
        test_feeders=test_feeders,
        fault_types=fault_types,
        description=str(payload.get("description", "")),
        test_fault_types=tuple(payload.get("test_fault_types", ())),
    )


# Chen Table 2 rows 6 to 9: train on one fault type, test EPRI ckt24 on another. Kept apart from load_split_specs so
# the Step 3 protocol report (scripts/run_protocol.py) is unchanged.
FAULT_TRANSFER_SPLITS = ("fault_slg_to_llg", "fault_ll_to_llg", "fault_lll_to_llg", "fault_llg_to_lll")


def load_fault_transfer_specs(protocol: Mapping[str, Any]) -> list[SplitSpec]:
    """The fault-type transfer splits that protocol.yaml defines (rows 6 to 9)."""

    splits_cfg = protocol["splits"]
    return [spec_from_mapping(name, splits_cfg[name]) for name in FAULT_TRANSFER_SPLITS if name in splits_cfg]


# Clean confirmation feeders: in no Chen split and never used for training, tuning or design. They are evaluated
# zero-shot with checkpoints that were trained on the row 2 or row 3 training sets (scripts/run_fresh_feeder_eval.py).
FRESH_FEEDER_SPLITS = ("fresh_ckt7", "fresh_ieee37")


def load_fresh_feeder_specs(protocol: Mapping[str, Any]) -> list[SplitSpec]:
    """The clean-confirmation-feeder splits that protocol.yaml defines."""

    splits_cfg = protocol["splits"]
    return [spec_from_mapping(name, splits_cfg[name]) for name in FRESH_FEEDER_SPLITS if name in splits_cfg]


def load_split_specs(protocol: Mapping[str, Any]) -> list[SplitSpec]:
    """Return RF-row and GGNN-row unseen_feeder plus size_transfer."""

    splits_cfg = protocol["splits"]
    return [
        spec_from_mapping("unseen_feeder", splits_cfg["unseen_feeder"], ggnn_row=False),
        spec_from_mapping("unseen_feeder", splits_cfg["unseen_feeder"], ggnn_row=True),
        spec_from_mapping("size_transfer", splits_cfg["size_transfer"]),
    ]


def split_spec_by_name(protocol: Mapping[str, Any], name: str) -> SplitSpec:
    """Return one locked split by name (`unseen_feeder`, `unseen_feeder_ggnn`, `size_transfer`, fault transfer)."""

    specs = {
        item.name: item
        for item in [*load_split_specs(protocol), *load_fault_transfer_specs(protocol), *load_fresh_feeder_specs(protocol)]
    }
    try:
        return specs[name]
    except KeyError as exc:
        raise KeyError(f"unknown split {name!r}; known {sorted(specs)}") from exc


def holdout_is_disjoint(spec: SplitSpec) -> bool:
    """True when no test feeder is also used for training."""

    return set(spec.train_feeders).isdisjoint(spec.test_feeders)
