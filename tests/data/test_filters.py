"""Load-time twin drop, bus mask, and IEEE37 type permutation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from data.filters import bus_only_mask, drop_lll_copies_of_llg, ieee37_type_vectors_permuted
from data.loaders import ScenarioBatch


def _batch(feeder: str, fault_type: str, features: np.ndarray, targets: np.ndarray) -> ScenarioBatch:
    n_scenarios = features.shape[0]
    return ScenarioBatch(
        feeder=feeder,
        fault_type=fault_type,
        features=features,
        targets=targets,
        feeder_index=np.zeros(n_scenarios, dtype=np.int64),
        source_path=Path(f"{feeder}_{fault_type}.pt"),
    )


def test_twin_filter_drops_lll_copies_of_llg() -> None:
    shared = np.arange(18, dtype=np.float32).reshape(1, 2, 9)
    unique = np.ones((1, 2, 9), dtype=np.float32)
    llg = _batch("EPRIckt5", "LLG", np.concatenate([shared, unique], axis=0), np.array([0, 1]))
    lll_features = np.concatenate([shared, np.full((1, 2, 9), 7.0, dtype=np.float32)], axis=0)
    lll = _batch("EPRIckt5", "LLL", lll_features, np.array([0, 1]))
    result = drop_lll_copies_of_llg(llg, lll)
    assert result.n_dropped == 1
    assert bool(result.keep[0]) is False
    assert bool(result.keep[1]) is True


def test_bus_only_keeps_type_zero_targets() -> None:
    features = np.zeros((3, 2, 9), dtype=np.float32)
    features[:, 1, 8] = 2
    features[1, 1, 8] = 2
    batch = _batch("IEEE123", "SLG", features, np.array([0, 1, 0]))
    result = bus_only_mask(batch)
    assert result.n_dropped == 1
    assert list(result.keep) == [True, False, True]


def test_ieee37_type_permutation_is_detected() -> None:
    slg = np.array([0.0, 2.0, 5.0])
    other = np.array([0.0, 5.0, 2.0])
    assert ieee37_type_vectors_permuted(slg, other)
    assert not ieee37_type_vectors_permuted(slg, slg.copy())
