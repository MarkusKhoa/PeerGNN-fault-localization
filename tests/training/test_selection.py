"""Val-grid ranking never inspects a test-set scorer."""

from __future__ import annotations

import pytest

from training.selection import TrialResult, grid_cells, mean_std, select_best_trial


def test_select_best_trial_uses_val_top1_not_test_labels() -> None:
    """Selector API takes precomputed val scores; a stub that peeked at test would not be called."""

    low_val = TrialResult(params=(("n_estimators", 100),), val_top1=0.40)
    high_val = TrialResult(params=(("n_estimators", 200),), val_top1=0.61)
    skipped = TrialResult(params=(("n_estimators", 50),), val_top1=0.99, skipped=True, skip_reason="MemoryError")
    best = select_best_trial([low_val, skipped, high_val])
    assert best.params == (("n_estimators", 200),)
    assert best.val_top1 == pytest.approx(0.61)


def test_grid_cells_preserve_yaml_order() -> None:
    cells = grid_cells({"n_estimators": (100, 200), "max_depth": (None, 20)})
    assert cells[0] == {"n_estimators": 100, "max_depth": None}
    assert cells[-1] == {"n_estimators": 200, "max_depth": 20}
    assert grid_cells(None) == [{}]


def test_mean_std_sample() -> None:
    mean, std = mean_std([1.0, 3.0, 5.0])
    assert mean == pytest.approx(3.0)
    assert std == pytest.approx(2.0)
