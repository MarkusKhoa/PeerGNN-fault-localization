"""Validation-set grid search. Never scores the test feeder."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Mapping

import numpy as np

from metrics.localization import LocalizationScores


@dataclass(frozen=True)
class TrialResult:
    """One grid cell scored on the train-feeder validation split."""

    params: tuple[tuple[str, Any], ...]
    val_top1: float
    skipped: bool = False
    skip_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = {key: value for key, value in self.params}
        payload["val_top1"] = self.val_top1
        payload["skipped"] = self.skipped
        if self.skip_reason:
            payload["skip_reason"] = self.skip_reason
        return payload


def grid_cells(grid: Mapping[str, tuple[Any, ...]] | None) -> list[dict[str, Any]]:
    """Cartesian product of YAML grid lists. Empty grid yields one empty dict."""

    if not grid:
        return [{}]
    keys = list(grid)
    combos = product(*(grid[key] for key in keys))
    return [dict(zip(keys, combo)) for combo in combos]


def params_tuple(params: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Stable frozen params for TrialResult."""

    return tuple(sorted(params.items(), key=lambda item: item[0]))


def select_best_trial(trials: list[TrialResult]) -> TrialResult:
    """Highest val Top-1 among cells that ran. Ties keep the first in YAML product order."""

    runnable = [trial for trial in trials if not trial.skipped]
    if not runnable:
        raise ValueError("every grid cell was skipped")
    best = runnable[0]
    for trial in runnable[1:]:
        if trial.val_top1 > best.val_top1:
            best = trial
    return best


def mean_std(values: list[float]) -> tuple[float, float]:
    """Sample std (ddof=1) when n>1, else 0."""

    array = np.asarray(values, dtype=np.float64)
    if array.size < 1:
        raise ValueError("no values to aggregate")
    mean = float(array.mean())
    std = 0.0 if array.size == 1 else float(array.std(ddof=1))
    return mean, std


def aggregate_scores(parts: list[LocalizationScores]) -> dict[str, dict[str, float]]:
    """Mean and std of locked localization metrics across seeds."""

    if not parts:
        raise ValueError("no seed scores to aggregate")
    names = ("top1", "top3", "top5", "f1_weighted", "bbe_hops", "bbe_norm", "wbe_hops", "wbe_norm")
    payload: dict[str, dict[str, float]] = {}
    for name in names:
        values = [float(getattr(part, name)) for part in parts]
        mean, std = mean_std(values)
        payload[name] = {"mean": mean, "std": std}
    return payload
