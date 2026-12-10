"""Scaler modes on already min-maxed channels. Does not invert SI units."""

from __future__ import annotations

from enum import Enum

import numpy as np

from data.loaders import ScenarioBatch

FAULT_CHANNELS = (0, 1, 2, 3)
PREFAULT_CHANNELS = (4, 5, 6, 7)


class ScalerMode(str, Enum):
    AS_RELEASED = "as_released"
    TRAIN_ONLY_DERIVED = "train_only_derived"
    PREFAULT_ONLY = "prefault_only"


def parse_scaler_mode(value: str) -> ScalerMode:
    try:
        return ScalerMode(value)
    except ValueError as exc:
        raise ValueError(f"unknown scaler mode {value!r}") from exc


def as_released_features(batch: ScenarioBatch) -> np.ndarray:
    """Return stored x unchanged."""

    return np.asarray(batch.features)


def derived_fault_minus_prefault(features: np.ndarray) -> np.ndarray:
    """Per-node Δ on matching fault/prefault channel pairs. Not SI units."""

    array = np.asarray(features, dtype=np.float64)
    if array.ndim != 3 or array.shape[-1] < 8:
        raise ValueError("features must include eight electrical channels")
    fault = array[:, :, FAULT_CHANNELS]
    prefault = array[:, :, PREFAULT_CHANNELS]
    return fault - prefault


def train_only_standardize(train_derived: np.ndarray, apply_to: np.ndarray) -> np.ndarray:
    """Center/scale derived features with train statistics only (Chen Row 5 rule)."""

    train = np.asarray(train_derived, dtype=np.float64)
    target = np.asarray(apply_to, dtype=np.float64)
    if train.ndim != 3 or target.ndim != 3:
        raise ValueError("derived tensors must be [n, nodes, channels]")
    mean = train.mean(axis=(0, 1), keepdims=True)
    std = train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    return (target - mean) / std


def prefault_referenced_contrast(features: np.ndarray) -> np.ndarray:
    """Fault minus prefault; documents the prefault_only mode."""

    return derived_fault_minus_prefault(features)
