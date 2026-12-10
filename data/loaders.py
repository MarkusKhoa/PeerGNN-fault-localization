"""Read TensorDataset feature files without rewriting them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from data.paths import feature_relative, resolve_release_file


@dataclass(frozen=True)
class ScenarioBatch:
    """One feeder × fault-type tensor, still in the as-released layout."""

    feeder: str
    fault_type: str
    features: np.ndarray
    targets: np.ndarray
    feeder_index: np.ndarray
    source_path: Path

    def __post_init__(self) -> None:
        if self.features.ndim != 3:
            raise ValueError(f"features must be [n, nodes, channels], got {self.features.shape}")
        n_scenarios = self.features.shape[0]
        if self.targets.shape[0] != n_scenarios or self.feeder_index.shape[0] != n_scenarios:
            raise ValueError("targets and feeder_index must match features rows")

    @property
    def n_scenarios(self) -> int:
        return int(self.features.shape[0])

    @property
    def n_nodes(self) -> int:
        return int(self.features.shape[1])

    @property
    def node_types(self) -> np.ndarray:
        return self.features[0, :, -1]


def load_feature_object(path: Path) -> TensorDataset:
    """Load a feature `.pt` and require a 3-tensor TensorDataset."""

    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise OSError(f"Failed to read features {path}") from exc
    if not isinstance(obj, TensorDataset):
        raise TypeError(f"{path} is {type(obj)}, expected TensorDataset")
    if len(obj.tensors) < 3:
        raise ValueError(f"{path} TensorDataset has {len(obj.tensors)} slots, expected (x, t, i)")
    return obj


def load_scenario_batch(data_root: Path, feeder: str, fault_type: str) -> ScenarioBatch:
    """Load (x, t, i) for one feeder and fault type. Never writes `.pt` files."""

    relative = feature_relative(feeder, fault_type)
    path = resolve_release_file(data_root, relative)
    dataset = load_feature_object(path)
    features = dataset.tensors[0].detach().cpu().numpy()
    targets = dataset.tensors[1].detach().cpu().numpy().astype(np.int64, copy=False)
    feeder_index = dataset.tensors[2].detach().cpu().numpy().astype(np.int64, copy=False)
    if targets.ndim > 1:
        targets = targets.reshape(targets.shape[0], -1)[:, 0]
    if feeder_index.ndim > 1:
        feeder_index = feeder_index.reshape(feeder_index.shape[0], -1)[:, 0]
    return ScenarioBatch(
        feeder=feeder,
        fault_type=fault_type,
        features=features,
        targets=targets,
        feeder_index=feeder_index,
        source_path=path,
    )
