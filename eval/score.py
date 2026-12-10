"""Inductive localization scoring for any NodeScorer."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data

from metrics.localization import LocalizationScores, score_batch
from models.baselines.base import as_numpy_scores


def score_graphs(
    scorer,
    graphs: Sequence[Data],
    hops_by_feeder: dict[str, np.ndarray],
    diameter_by_feeder: dict[str, int],
    device: torch.device,
    *,
    from_logits: bool = True,
) -> LocalizationScores:
    """Score a sequence of graphs with BFS hops on A."""

    if len(graphs) < 1:
        raise ValueError("no eval graphs")
    is_module = isinstance(scorer, nn.Module)
    if is_module:
        scorer.eval()
        scorer.to(device)
    logits_by_feeder: dict[str, list[np.ndarray]] = defaultdict(list)
    targets_by_feeder: dict[str, list[int]] = defaultdict(list)
    context = torch.no_grad() if is_module else _NullContext()
    with context:
        for index in range(len(graphs)):
            graph = graphs[index]
            local = graph.to(device) if is_module else graph
            scores = as_numpy_scores(scorer.score(local))
            feeder = str(graph.feeder)
            logits_by_feeder[feeder].append(scores)
            targets_by_feeder[feeder].append(int(graph.y.item()))
    parts: list[LocalizationScores] = []
    for feeder, rows in logits_by_feeder.items():
        try:
            hops = hops_by_feeder[feeder]
            diameter = diameter_by_feeder[feeder]
        except KeyError as exc:
            raise KeyError(f"missing hops/diameter for feeder {feeder}") from exc
        stacked = np.stack(rows, axis=0)
        targets = np.asarray(targets_by_feeder[feeder], dtype=np.int64)
        parts.append(score_batch(stacked, targets, hops, diameter, from_logits=from_logits))
    return _weighted_mean(parts)


class _NullContext:
    """No-op context manager for sklearn scorers."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> bool:
        return False


def _weighted_mean(parts: list[LocalizationScores]) -> LocalizationScores:
    total = sum(part.n_scenarios for part in parts)
    if total < 1:
        raise ValueError("empty localization parts")
    if len(parts) == 1:
        return parts[0]
    radii = sorted(parts[0].coverage_at_r)
    coverage = {
        radius: sum(part.coverage_at_r[radius] * part.n_scenarios for part in parts) / total
        for radius in radii
    }
    return LocalizationScores(
        n_scenarios=total,
        top1=sum(part.top1 * part.n_scenarios for part in parts) / total,
        top3=sum(part.top3 * part.n_scenarios for part in parts) / total,
        top5=sum(part.top5 * part.n_scenarios for part in parts) / total,
        f1_weighted=sum(part.f1_weighted * part.n_scenarios for part in parts) / total,
        bbe_hops=sum(part.bbe_hops * part.n_scenarios for part in parts) / total,
        bbe_norm=sum(part.bbe_norm * part.n_scenarios for part in parts) / total,
        wbe_hops=sum(part.wbe_hops * part.n_scenarios for part in parts) / total,
        wbe_norm=sum(part.wbe_norm * part.n_scenarios for part in parts) / total,
        coverage_at_r=coverage,
    )
