"""Derived scaler modes must not use test-set statistics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from data.loaders import ScenarioBatch
from data.scalers import (
    as_released_features,
    derived_fault_minus_prefault,
    parse_scaler_mode,
    train_only_standardize,
)


def test_as_released_is_identity() -> None:
    features = np.ones((2, 3, 9), dtype=np.float32)
    batch = ScenarioBatch(
        feeder="IEEE34",
        fault_type="SLG",
        features=features,
        targets=np.zeros(2, dtype=np.int64),
        feeder_index=np.zeros(2, dtype=np.int64),
        source_path=Path("x.pt"),
    )
    assert np.array_equal(as_released_features(batch), features)


def test_train_only_standardize_ignores_test_mean() -> None:
    train = np.zeros((4, 2, 4), dtype=np.float64)
    train[:, :, 0] = 2.0
    test = np.ones((1, 2, 4), dtype=np.float64) * 100.0
    scaled_train = train_only_standardize(train, train)
    scaled_test = train_only_standardize(train, test)
    assert abs(float(scaled_train[:, :, 0].mean())) < 1e-9
    assert scaled_test[0, 0, 0] == pytest.approx(98.0)


def test_derived_contrast_is_fault_minus_prefault() -> None:
    features = np.zeros((1, 1, 9), dtype=np.float64)
    features[0, 0, 0] = 5.0
    features[0, 0, 4] = 2.0
    delta = derived_fault_minus_prefault(features)
    assert delta[0, 0, 0] == 3.0


def test_parse_scaler_mode_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unknown scaler mode"):
        parse_scaler_mode("invert_si")
