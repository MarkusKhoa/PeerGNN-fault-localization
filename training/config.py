"""Typed shared harness config from configs/train.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class ProbeSpec:
    """Harness probe hyperparameters. Not a paper architecture."""

    name: str
    hidden_dim: int
    n_layers: int
    dropout: float
    in_channels: int

    def __post_init__(self) -> None:
        if self.hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.in_channels < 1:
            raise ValueError("in_channels must be >= 1")


@dataclass(frozen=True)
class SmokeSpec:
    """Small-graph smoke: subset of Chen unseen-feeder, not Table 2."""

    train_feeders: tuple[str, ...]
    eval_feeders: tuple[str, ...]
    loader_check_feeders: tuple[str, ...]
    fault_types: tuple[str, ...]
    scaler: str
    max_nodes: int
    max_epochs: int
    max_train_scenarios: int
    max_eval_scenarios: int

    def __post_init__(self) -> None:
        if not self.train_feeders:
            raise ValueError("smoke train_feeders is empty")
        if not self.eval_feeders:
            raise ValueError("smoke eval_feeders is empty")
        overlap = set(self.train_feeders) & set(self.eval_feeders)
        if overlap:
            raise ValueError(f"smoke train/eval feeder overlap {sorted(overlap)}")
        if "DISCOp21" in self.train_feeders:
            raise ValueError("DISCOp21 must not be in smoke train_feeders")
        if not self.fault_types:
            raise ValueError("smoke fault_types is empty")
        if self.max_nodes < 1:
            raise ValueError("max_nodes must be >= 1")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be >= 1")
        if self.max_train_scenarios < 1 or self.max_eval_scenarios < 1:
            raise ValueError("scenario caps must be >= 1")


@dataclass(frozen=True)
class TrainConfig:
    """Step 3 harness config loaded from configs/train.yaml."""

    workspace_root: Path
    protocol_path: Path
    reports_dir: Path
    device_spec: str
    seed: int
    batch_size_scenarios: int
    node_slot_budget: int
    eval_batch_multiplier: int
    graph_library: str
    learning_rate: float
    probe: ProbeSpec
    smoke: SmokeSpec

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        if self.batch_size_scenarios < 1:
            raise ValueError("batch_size_scenarios must be >= 1")
        if self.node_slot_budget < 1:
            raise ValueError("node_slot_budget must be >= 1")
        if self.eval_batch_multiplier < 1:
            raise ValueError("eval_batch_multiplier must be >= 1")
        if self.graph_library != "pyg":
            raise ValueError(f"graph_library must be 'pyg', got {self.graph_library!r}")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0")


def load_train_config(path: Path, *, repo_root: Path) -> TrainConfig:
    """Parse train.yaml into TrainConfig."""

    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise OSError(f"Failed to read train config {path}") from exc
    if not isinstance(payload, Mapping):
        raise TypeError(f"{path} must contain a mapping")
    return train_config_from_mapping(payload, repo_root=repo_root)


def train_config_from_mapping(
    payload: Mapping[str, Any],
    *,
    repo_root: Path,
) -> TrainConfig:
    """Build TrainConfig from an already-loaded mapping."""

    raw_workspace = str(payload.get("workspace_root", ".")).strip()
    workspace = repo_root if raw_workspace in {".", ""} else Path(raw_workspace).resolve()
    protocol_raw = Path(str(payload.get("protocol", "configs/protocol.yaml")))
    protocol_path = protocol_raw if protocol_raw.is_absolute() else (workspace / protocol_raw)
    reports_dir = workspace / str(payload.get("outputs", {}).get("reports_dir", "reports/step04_train"))
    probe_cfg = payload["probe"]
    smoke_cfg = payload["smoke"]
    optimizer_cfg = payload.get("optimizer", {})
    return TrainConfig(
        workspace_root=workspace,
        protocol_path=protocol_path,
        reports_dir=reports_dir,
        device_spec=str(payload.get("device", "auto")),
        seed=int(payload.get("seed", 0)),
        batch_size_scenarios=int(payload.get("batch_size_scenarios", 1)),
        node_slot_budget=int(payload.get("node_slot_budget", 160000)),
        eval_batch_multiplier=int(payload.get("eval_batch_multiplier", 2)),
        graph_library=str(payload.get("graph_library", "pyg")),
        learning_rate=float(optimizer_cfg.get("lr", 1e-3)),
        probe=ProbeSpec(
            name=str(probe_cfg.get("name", "harness_probe")),
            hidden_dim=int(probe_cfg["hidden_dim"]),
            n_layers=int(probe_cfg.get("n_layers", 1)),
            dropout=float(probe_cfg.get("dropout", 0.0)),
            in_channels=int(probe_cfg.get("in_channels", 9)),
        ),
        smoke=SmokeSpec(
            train_feeders=tuple(smoke_cfg["train_feeders"]),
            eval_feeders=tuple(smoke_cfg["eval_feeders"]),
            loader_check_feeders=tuple(smoke_cfg.get("loader_check_feeders", ())),
            fault_types=tuple(smoke_cfg["fault_types"]),
            scaler=str(smoke_cfg.get("scaler", "as_released")),
            max_nodes=int(smoke_cfg["max_nodes"]),
            max_epochs=int(smoke_cfg["max_epochs"]),
            max_train_scenarios=int(smoke_cfg["max_train_scenarios"]),
            max_eval_scenarios=int(smoke_cfg["max_eval_scenarios"]),
        ),
    )
