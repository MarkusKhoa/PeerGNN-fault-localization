"""Pure helpers for the leakage and confirmation checks. Nothing here trains a model or touches report files."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import torch


def permute_graph(x: torch.Tensor, edge_index: torch.Tensor, perm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Relabel the nodes of a graph: new node ``j`` is old node ``perm[j]``.

    ``x`` is [nodes, channels] or [batch, nodes, channels]. Returns the permuted features, the edge index in the new
    labels and ``inverse`` (``inverse[old] = new``), which maps old targets to new ones.
    """

    perm = torch.as_tensor(perm, dtype=torch.long, device=x.device)
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(perm.numel(), dtype=torch.long, device=x.device)
    return x.index_select(-2, perm), inverse[edge_index.to(x.device)], inverse


def permutation_gap(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, seed: int = 0) -> tuple[float, float, float]:
    """How much a model's answer changes when the node order is shuffled.

    Returns (largest absolute logit difference, share of scenarios whose argmax node is unchanged, largest absolute
    logit). A model that does not read node positions gives a gap that is float32 rounding relative to the last value
    (about 1e-5 or less) and a share of 1.0. ``x`` is [batch, nodes, channels].
    """

    n_nodes = int(x.shape[-2])
    perm = torch.as_tensor(np.random.default_rng(seed).permutation(n_nodes), dtype=torch.long, device=x.device)
    edge_index = edge_index.to(x.device)
    x_perm, edge_perm, inverse = permute_graph(x, edge_index, perm)
    model.eval()
    with torch.no_grad():
        base = model.encode(x, edge_index)
        moved = model.encode(x_perm, edge_perm)
    base_in_new_order = base.index_select(-1, perm)
    gap = float((base_in_new_order - moved).abs().max())
    same = float((inverse[base.argmax(dim=-1)] == moved.argmax(dim=-1)).float().mean())
    return gap, same, float(base.abs().max())


def exact_overlap(hashes_a: Iterable[str], hashes_b: Iterable[str]) -> int:
    """How many items of ``hashes_a`` also appear in ``hashes_b`` (content hashes of scenarios)."""

    other = set(hashes_b)
    return sum(1 for item in hashes_a if item in other)


def location_bootstrap_ci(per_scenario: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Top-1 and a 95% interval from resampling fault locations (not scenarios) with replacement.

    Scenarios that share a location are nearly identical, so the effective sample size is the number of locations.
    ``per_scenario`` needs columns ``target`` and ``top1``.
    """

    grouped = per_scenario.groupby("target")["top1"].agg(["sum", "count"])
    hits, counts = grouped["sum"].to_numpy(dtype=float), grouped["count"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, hits.size, size=(n_boot, hits.size))
    samples = hits[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(hits.sum() / counts.sum()), float(low), float(high)


def paired_location_ci(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean per-location Top-1 difference a - b (each averaged over its scenarios and seeds) and a 95% interval.

    Both frames need ``target`` and ``top1`` and must cover the same locations.
    """

    rate_a = a.groupby("target")["top1"].mean()
    rate_b = b.groupby("target")["top1"].mean()
    common = rate_a.index.intersection(rate_b.index)
    if len(common) == 0:
        raise ValueError("the two frames share no fault locations")
    diff = (rate_a.loc[common] - rate_b.loc[common]).to_numpy(dtype=float)
    picks = np.random.default_rng(seed).integers(0, diff.size, size=(n_boot, diff.size))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def chance_levels(node_types: Sequence[int] | np.ndarray, targets: Sequence[int] | np.ndarray) -> dict[str, float]:
    """Top-1 that a guess with no measurements could reach on a feeder.

    ``uniform`` picks any node at random. ``type_prior`` knows which node type is the most often faulted and then picks
    a node of that type at random (an upper bound for a model that only learned a node-type prior).
    """

    types = np.asarray(node_types).round().astype(int)
    truth_types = types[np.asarray(targets, dtype=int)]
    best = 0.0
    for code in np.unique(types):
        n_of_type = int((types == code).sum())
        best = max(best, float((truth_types == code).mean()) / n_of_type)
    return {"uniform": 1.0 / types.size, "type_prior": best}
