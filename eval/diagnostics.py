"""Measurements that test the claims behind the model, not just its accuracy.

* ``sensitivity_profile``: how much the score of the true node depends on inputs k hops away (Topping-style
  influence, the measured version of "does the signal from far away still arrive").
* ``accuracy_by_group``: Top-1 and hop error by true-node depth or by true-node equipment type, from per-scenario rows.
* ``sweep_type_tables``: what the sweep model learned about each equipment type.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from training.batching import stack_same_feeder
from training.dataset import ScenarioGraphDataset

ELECTRICAL_CHANNELS = slice(0, 8)  # channel 8 is the equipment type, which is not a measurement


def sensitivity_profile(
    scorer: nn.Module,
    dataset: ScenarioGraphDataset,
    device: torch.device,
    *,
    n_scenarios: int = 100,
    seed: int = 0,
) -> pd.DataFrame:
    """Mean share of influence per node, by hop distance from the true node.

    For each sampled scenario, take the gradient of the true node's logit with respect to the electrical inputs of
    every node, turn it into one influence value per node (L2 norm over channels), and divide by the total so each
    scenario sums to 1. Then average, over scenarios, the share a node at hop distance k carries. A curve that stays
    flat as k grows means far-away inputs still matter; a curve that collapses means they are squashed out.
    """

    if not hasattr(scorer, "encode"):
        raise TypeError("scorer needs an encode(features, edge_index) method")
    scorer = scorer.to(device).eval()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(dataset), size=min(n_scenarios, len(dataset)), replace=False)
    hops_by_feeder = dataset.hops_by_feeder()
    shares: dict[int, list[float]] = defaultdict(list)
    used = 0
    for index in chosen:
        features, targets, edge_index, feeder, _n = stack_same_feeder(dataset, np.array([int(index)]), device)
        x = features.clone().requires_grad_(True)
        logits = scorer.encode(x, edge_index)
        target = int(targets[0])
        (gradient,) = torch.autograd.grad(logits[0, target], x)
        influence = gradient[0, :, ELECTRICAL_CHANNELS].norm(dim=-1).detach().cpu().numpy()
        total = float(influence.sum())
        if total <= 0.0:
            continue
        used += 1
        share = influence / total
        hop_row = hops_by_feeder[feeder][target]
        for hop in np.unique(hop_row):
            shares[int(hop)].append(float(share[hop_row == hop].mean()))
    rows = [
        {"hop": hop, "mean_share_per_node": float(np.mean(values)), "n_scenarios": len(values)}
        for hop, values in sorted(shares.items())
    ]
    frame = pd.DataFrame(rows)
    frame.attrs["scenarios_used"] = used
    return frame


def accuracy_by_group(rows: Sequence[dict[str, Any]] | pd.DataFrame, by: str, bins: Sequence[float] | None = None) -> pd.DataFrame:
    """Top-1, mean hop error and count by ``by`` (a per-scenario column), optionally cut into bins."""

    frame = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows.copy()
    if bins is not None:
        labels = [f"{int(lo)} to {int(hi) - 1}" if hi != np.inf else f"{int(lo)}+" for lo, hi in zip(bins[:-1], bins[1:])]
        frame["group"] = pd.cut(frame[by], bins=list(bins), right=False, labels=labels)
    else:
        frame["group"] = frame[by]
    out = (
        frame.groupby("group", observed=True)
        .agg(top1=("top1", "mean"), hop_error=("hop_error", "mean"), n=("top1", "size"))
        .reset_index()
    )
    return out


def sweep_type_tables(model: Any) -> tuple[np.ndarray, pd.DataFrame]:
    """Type embeddings [n_types, d] and, per type, how strongly the typed correction changes the message.

    The effective message matrix for sender type t is W + V_t U_tᵀ (row-vector convention). The correction ratio is
    ||V_t U_tᵀ|| / ||W||: 0 means the type is treated like every other, larger means a more type-specific rule.
    """

    if getattr(model, "type_emb", None) is None:
        raise ValueError("model has no type embedding (typed=False)")
    embedding = model.type_emb.weight.detach().cpu().numpy()
    rows = []
    for direction, base, v, u in (
        ("up", model.up_message, model.up_v, model.up_u),
        ("down", model.down_message, model.down_v, model.down_u),
    ):
        w_norm = float(torch.linalg.norm(base.weight.detach()).cpu())
        v_np, u_np = v.detach().cpu().numpy(), u.detach().cpu().numpy()
        for t in range(v_np.shape[0]):
            extra = float(np.linalg.norm(v_np[t] @ u_np[t].T))
            rows.append({"type": t, "direction": direction, "correction": extra, "ratio": extra / w_norm})
    return embedding, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Failure analysis: training curves, error structure, signal strength
# ---------------------------------------------------------------------------


def training_curves(log_path: Any) -> dict[tuple[str, int], pd.DataFrame]:
    """Per-epoch train and validation loss for every run in a ``logs/train.log``, keyed by (yaml stem, seed).

    A run's epochs are the ``epoch=N train_loss=...`` and ``epoch=N val_loss=...`` lines since the previous
    ``wrote <run dir>/<stem>/seed_<seed>`` line, which closes the run. Runs that never wrote a result are dropped.
    """

    import re
    from pathlib import Path

    train: dict[int, float] = {}
    val: dict[int, float] = {}
    curves: dict[tuple[str, int], pd.DataFrame] = {}
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        match = re.search(r"epoch=(\d+) train_loss=([\d.]+)", line)
        if match:
            epoch = int(match.group(1))
            if epoch == 1:  # a new training run starts; anything buffered belonged to an unfinished grid trial
                train, val = {}, {}
            train[epoch] = float(match.group(2))
            continue
        match = re.search(r"epoch=(\d+) val_loss=([\d.]+)", line)
        if match:
            val[int(match.group(1))] = float(match.group(2))
            continue
        match = re.search(r"wrote .*/([^/]+)/seed_(\d+)\b", line)
        if match and train:
            epochs = sorted(train)
            curves[(match.group(1), int(match.group(2)))] = pd.DataFrame(
                {"epoch": epochs, "train_loss": [train[e] for e in epochs], "val_loss": [val.get(e, np.nan) for e in epochs]}
            )
            train, val = {}, {}
    return curves


def type_confusion(
    rows: Sequence[dict[str, Any]] | pd.DataFrame, types: Sequence[int], columns: Sequence[int] | None = None
) -> pd.DataFrame:
    """Row-normalised confusion between the equipment type of the true node (rows) and of the predicted node (columns)."""

    frame = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
    frame = frame.reset_index(drop=True)
    counts = pd.crosstab(frame["true_type"], frame["pred_type"]).reindex(index=list(types), columns=list(types if columns is None else columns), fill_value=0)
    return counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)


def hop_error_cdf(rows: Sequence[dict[str, Any]] | pd.DataFrame, max_hop: int = 20) -> pd.DataFrame:
    """Share of scenarios whose answer lies within h hops of the true node, for h = 0..max_hop."""

    frame = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
    errors = frame["hop_error"].to_numpy()
    return pd.DataFrame({"hop": np.arange(max_hop + 1), "share": [float((errors <= h).mean()) for h in range(max_hop + 1)]})


def paired_correctness(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, float]:
    """Scenario-by-scenario agreement of two models on Top-1, plus the Top-1 of an oracle that picks the right one."""

    merged = a[["scenario", "top1"]].merge(b[["scenario", "top1"]], on="scenario", suffixes=("_a", "_b"))
    if len(merged) != len(a) or len(merged) != len(b):
        raise ValueError("the two models were not scored on the same scenarios")
    right_a, right_b = merged["top1_a"].astype(bool), merged["top1_b"].astype(bool)
    n = float(len(merged))
    return {
        "n": n,
        "both": float((right_a & right_b).sum()),
        "only_a": float((right_a & ~right_b).sum()),
        "only_b": float((~right_a & right_b).sum()),
        "neither": float((~right_a & ~right_b).sum()),
        "top1_a": float(right_a.mean()),
        "top1_b": float(right_b.mean()),
        "oracle_top1": float((right_a | right_b).mean()),
    }


def signal_contrast(dataset: ScenarioGraphDataset, n_scenarios: int = 300, seed: int = 0) -> pd.DataFrame:
    """How visible the fault is in the raw inputs, per feeder.

    For each sampled scenario, the fault-minus-prefault change (mean absolute value over the four measurement pairs)
    is averaged at the true node, at its direct neighbours (1 hop), at 2 to 4 hops and at 5 or more hops. A large
    ratio between the true node and the far nodes means the fault is easy to see; a ratio near 1 means it is not.
    """

    from data.scalers import derived_fault_minus_prefault

    rng = np.random.default_rng(seed)
    hops_by_feeder = dataset.hops_by_feeder()
    rows = []
    for feeder in sorted(dataset.feeders()):
        indices = [i for i in range(len(dataset)) if dataset.feeder_of(i) == feeder]
        chosen = rng.choice(indices, size=min(n_scenarios, len(indices)), replace=False)
        sums = {"true": [], "hop1": [], "hop2to4": [], "hop5plus": []}
        for index in chosen:
            features, target, _ = dataset.node_rows(int(index))
            change = np.abs(derived_fault_minus_prefault(features[None])[0]).mean(axis=-1)
            hop_row = hops_by_feeder[feeder][target]
            sums["true"].append(float(change[target]))
            for name, mask in (("hop1", hop_row == 1), ("hop2to4", (hop_row >= 2) & (hop_row <= 4)), ("hop5plus", hop_row >= 5)):
                if mask.any():
                    sums[name].append(float(change[mask].mean()))
        row = {"feeder": feeder, "n": len(chosen)}
        row.update({name: float(np.mean(values)) if values else float("nan") for name, values in sums.items()})
        rows.append(row)
    return pd.DataFrame(rows)
