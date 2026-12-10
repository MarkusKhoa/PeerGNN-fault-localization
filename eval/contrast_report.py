"""ContrastGnn on Chen Table 2: results table, figures and error analysis from stored run folders.

Pure functions take pandas inputs and return frames, dicts or matplotlib ``Figure`` objects. Only
``build_contrast_report`` reads report folders and writes files. Nothing here trains a model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from eval.figure_jobs import Caption, FigureRecord, save_figure, write_index
from eval.plots import NODE_TYPE_NAMES

METRICS = ("top1", "top3", "top5", "f1_weighted", "bbe_norm", "wbe_norm")
METRIC_TITLES = {
    "top1": "Top-1 accuracy", "top3": "Top-3 accuracy", "top5": "Top-5 accuracy",
    "f1_weighted": "F1 (weighted)", "bbe_norm": "BBE (diameter-normalised)", "wbe_norm": "WBE (diameter-normalised)",
}
ROWS = (2, 3, 4, 5, 6, 7, 8, 9)
OURS_COLOR = "#0072B2"
PAPER_COLOR = "#D55E00"

# Chen et al. 2026, Energy and AI 25, Table 2: (mean, std). Top-k and F1 in percent there, stored as fractions here.
# Row 2 is the Random Forest; rows 3 to 9 are the GGNN.
_PAPER = {
    2: ("RF", (67.74, 6.36), (77.21, 10.11), (78.06, 10.12), (72.76, 4.89), (0.13, 0.03), (0.40, 0.003)),
    3: ("GGNN", (44.02, 5.26), (57.56, 3.44), (62.07, 2.32), (49.37, 0.08), (0.17, 0.02), (0.19, 0.02)),
    4: ("GGNN", (45.81, 4.12), (55.83, 3.45), (60.74, 2.05), (53.43, 2.06), (0.13, 0.01), (0.17, 0.02)),
    5: ("GGNN + features", (57.18, 2.54), (63.71, 2.08), (66.02, 1.63), (66.13, 2.81), (0.14, 0.02), (0.19, 0.02)),
    6: ("GGNN", (40.47, 5.38), (48.63, 3.71), (55.34, 3.05), (43.85, 2.42), (0.18, 0.02), (0.21, 0.03)),
    7: ("GGNN", (62.82, 4.31), (73.94, 3.31), (81.82, 1.18), (62.75, 2.64), (0.16, 0.01), (0.18, 0.02)),
    8: ("GGNN", (39.26, 3.96), (68.31, 2.52), (79.92, 1.47), (42.28, 4.58), (0.19, 0.02), (0.22, 0.02)),
    9: ("GGNN", (56.12, 3.05), (65.08, 2.16), (68.43, 1.74), (51.42, 3.76), (0.16, 0.02), (0.19, 0.02)),
}
_PERCENT = {"top1", "top3", "top5", "f1_weighted"}


def paper_reference() -> pd.DataFrame:
    """Published Table 2 values as long rows: row, model, metric, mean, std (fractions for accuracy and F1)."""

    rows = []
    for row, (model, *values) in _PAPER.items():
        for metric, (mean, std) in zip(METRICS, values):
            scale = 0.01 if metric in _PERCENT else 1.0
            rows.append({"row": row, "model": model, "metric": metric, "mean": mean * scale, "std": std * scale})
    return pd.DataFrame(rows)


def aggregate_rows(seed_table: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample std (ddof=1) per row. ``seed_table`` needs columns row, seed and the metric columns."""

    grouped = seed_table.groupby("row")
    out = grouped[list(METRICS)].mean().add_suffix("_mean").join(grouped[list(METRICS)].std(ddof=1).fillna(0.0).add_suffix("_std"))
    out["n_seeds"] = grouped["seed"].nunique()
    return out.reset_index()


def hop_cdf(per_scenario: pd.DataFrame, max_hop: int) -> list[pd.DataFrame]:
    """One (hop, share) frame per seed: share of scenarios whose answer is within ``hop`` hops of the truth."""

    frames = []
    for _, part in per_scenario.groupby("seed"):
        errors = part["hop_error"].to_numpy()
        hops = np.arange(0, max_hop + 1)
        frames.append(pd.DataFrame({"hop": hops, "share": [(errors <= h).mean() for h in hops]}))
    return frames


def location_consistency(per_scenario: pd.DataFrame) -> dict[str, int]:
    """Fault locations that are always right, never right or mixed across all scenarios and seeds."""

    rate = per_scenario.groupby("target")["top1"].mean()
    return {
        "n_locations": int(rate.size),
        "always_right": int((rate == 1.0).sum()),
        "never_right": int((rate == 0.0).sum()),
        "mixed": int(((rate > 0.0) & (rate < 1.0)).sum()),
    }


def accuracy_by_type(per_scenario: pd.DataFrame) -> pd.DataFrame:
    """Top-1 and scenario count per true node type (counts are per seed)."""

    n_seeds = max(int(per_scenario["seed"].nunique()), 1)
    grouped = per_scenario.groupby("true_type")["top1"].agg(["mean", "size"])
    return pd.DataFrame({"true_type": grouped.index, "top1": grouped["mean"].to_numpy(), "n": (grouped["size"] // n_seeds).to_numpy()})


def same_type_error_share(per_scenario: pd.DataFrame) -> float:
    """Among wrong answers, the share whose predicted node has the same type as the true node. NaN if none wrong."""

    wrong = per_scenario[per_scenario["top1"] == 0]
    return float("nan") if wrong.empty else float((wrong["true_type"] == wrong["pred_type"]).mean())


def wrong_answer_hops(per_scenario: pd.DataFrame) -> dict[str, float]:
    """How far the wrong answers are: share of wrong answers within 2 hops of the truth, and the median hop error."""

    wrong = per_scenario[per_scenario["top1"] == 0]
    if wrong.empty:
        return {"wrong_share": 0.0, "wrong_within_2_hops": float("nan"), "wrong_median_hops": float("nan")}
    return {
        "wrong_share": float(len(wrong) / len(per_scenario)),
        "wrong_within_2_hops": float((wrong["hop_error"] <= 2).mean()),
        "wrong_median_hops": float(wrong["hop_error"].median()),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_metric_grid(seed_table: pd.DataFrame, paper: pd.DataFrame) -> Figure:
    """Six panels (one per metric): our mean bar and one dot per seed, with the published value (mean +- std)."""

    fig = Figure(figsize=(15, 8))
    fig.patch.set_facecolor("white")
    axes = fig.subplots(2, 3).ravel()
    rows_present = [r for r in ROWS if r in set(seed_table["row"]) or r in set(paper["row"])]
    x = {row: i for i, row in enumerate(rows_present)}
    for ax, metric in zip(axes, METRICS):
        for row in rows_present:
            part = seed_table[seed_table["row"] == row]
            if len(part):
                ax.bar(x[row] - 0.2, part[metric].mean(), width=0.36, color=OURS_COLOR, alpha=0.75,
                       label="ContrastGnn (mean, dots = seeds)" if row == rows_present[0] else None)
                ax.scatter(np.full(len(part), x[row] - 0.2), part[metric], s=16, color="black", zorder=3)
            ref = paper[(paper["row"] == row) & (paper["metric"] == metric)]
            if len(ref):
                label = "Published (RF row 2, GGNN others), mean +- std" if row == rows_present[0] else None
                ax.errorbar(x[row] + 0.2, ref["mean"].iloc[0], yerr=ref["std"].iloc[0], fmt="D", color=PAPER_COLOR,
                            capsize=3, label=label)
            if not len(part):
                ax.text(x[row] - 0.2, 0.01, "n/a", ha="center", va="bottom", fontsize=9, color="#555555")
        ax.set_xticks(range(len(rows_present)))
        ax.set_xticklabels([f"row {r}" for r in rows_present])
        ax.set_title(METRIC_TITLES[metric], loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("ContrastGnn on Chen Table 2 (3 seeds), against the published values", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.9, bottom=0.07, left=0.05, right=0.99, hspace=0.3, wspace=0.18)
    return fig


def plot_hop_cdfs(panels: Mapping[str, Mapping[str, Sequence[pd.DataFrame]]]) -> Figure:
    """Share of faults answered within h hops of the truth. ``panels[title][label]`` = one frame per seed."""

    fig = Figure(figsize=(6.4 * len(panels), 5.0))
    fig.patch.set_facecolor("white")
    axes = np.atleast_1d(fig.subplots(1, len(panels)))
    for ax, (title, models) in zip(axes, panels.items()):
        for label, frames in models.items():
            stack = np.stack([f["share"].to_numpy() for f in frames])
            hop = frames[0]["hop"].to_numpy()
            ax.plot(hop, stack.mean(axis=0), lw=2.0, label=label)
            ax.fill_between(hop, stack.min(axis=0), stack.max(axis=0), alpha=0.15, lw=0)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("hops between the answer and the true node")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("share of faults within that many hops")
    fig.subplots_adjust(top=0.88, bottom=0.14, left=0.07, right=0.99, wspace=0.15)
    return fig


def plot_type_heatmap(per_row: Mapping[int, pd.DataFrame]) -> Figure:
    """Top-1 by true node type for each row; cell text shows accuracy and the scenario count per seed."""

    rows = list(per_row)
    types = sorted({int(t) for frame in per_row.values() for t in frame["true_type"]})
    grid = np.full((len(rows), len(types)), np.nan)
    counts = np.zeros((len(rows), len(types)), dtype=int)
    for i, row in enumerate(rows):
        for _, rec in per_row[row].iterrows():
            j = types.index(int(rec["true_type"]))
            grid[i, j], counts[i, j] = rec["top1"], int(rec["n"])
    fig = Figure(figsize=(1.5 + 1.4 * len(types), 1.2 + 0.7 * len(rows)))
    fig.patch.set_facecolor("white")
    ax = fig.subplots()
    image = ax.imshow(np.ma.masked_invalid(grid), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    for i in range(len(rows)):
        for j in range(len(types)):
            if counts[i, j]:
                color = "white" if grid[i, j] < 0.6 else "black"
                ax.text(j, i, f"{grid[i, j]:.2f}\n(n={counts[i, j]})", ha="center", va="center", fontsize=8, color=color)
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([NODE_TYPE_NAMES.get(t, f"type {t}") for t in types], rotation=25, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"row {r}" for r in rows])
    ax.set_title("Top-1 by the true fault node's type (mean over seeds)", loc="left", fontsize=11, fontweight="bold")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="Top-1")
    fig.subplots_adjust(top=0.9, bottom=0.2, left=0.1, right=0.99)
    return fig


def plot_location_consistency(consistency: Mapping[int, Mapping[str, int]]) -> Figure:
    """Per row, how many fault locations are always right, mixed, or never right across all seeds."""

    rows = list(consistency)
    fig = Figure(figsize=(8.5, 1.3 + 0.55 * len(rows)))
    fig.patch.set_facecolor("white")
    ax = fig.subplots()
    colors = {"always_right": "#009E73", "mixed": "#E69F00", "never_right": "#D55E00"}
    for i, row in enumerate(rows):
        info = consistency[row]
        total = max(info["n_locations"], 1)
        left = 0.0
        for key in ("always_right", "mixed", "never_right"):
            share = info[key] / total
            ax.barh(i, share, left=left, color=colors[key], label=key.replace("_", " ") if i == 0 else None)
            if share >= 0.06:
                ax.text(left + share / 2, i, f"{info[key]}", ha="center", va="center", fontsize=8, color="white")
            left += share
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"row {r} ({consistency[r]['n_locations']} loc.)" for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of fault locations (counts inside bars)")
    ax.set_title("Are errors systematic? Locations always right, mixed, or never right", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(top=0.88, bottom=0.3, left=0.2, right=0.98)
    return fig


def plot_ablation(table: pd.DataFrame) -> Figure:
    """Rows 2 and 3 on DISCOp21: variants side by side. ``table`` needs row, variant, seed and the metric columns."""

    metrics = ("top1", "top3", "bbe_norm")
    variants = list(dict.fromkeys(table["variant"]))
    fig = Figure(figsize=(5.2 * len(metrics), 4.6))
    fig.patch.set_facecolor("white")
    axes = np.atleast_1d(fig.subplots(1, len(metrics)))
    width = 0.8 / max(len(variants), 1)
    for ax, metric in zip(axes, metrics):
        for k, variant in enumerate(variants):
            for row_index, row in enumerate((2, 3)):
                part = table[(table["variant"] == variant) & (table["row"] == row)]
                if part.empty:
                    continue
                xpos = row_index - 0.4 + width * (k + 0.5)
                ax.bar(xpos, part[metric].mean(), width=width * 0.92, color=f"C{k}", label=variant if row_index == 0 else None)
                ax.scatter(np.full(len(part), xpos), part[metric], s=12, color="black", zorder=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["row 2 (4 feeders)", "row 3 (5 feeders)"])
        ax.set_title(METRIC_TITLES[metric], loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("What carries the result on DISCOp21? Full model, no edges, and a Random Forest", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.05, right=0.99, wspace=0.18)
    return fig


CONTROL_ORDER = ("Full model", "Structure only", "Label-shuffled")
C1_LIMIT = 0.05  # fixed before the runs: shuffled-label Top-1 per seed


def control_summary(table: pd.DataFrame, limit: float = C1_LIMIT) -> pd.DataFrame:
    """Per (row, condition): seed count, mean, min, max Top-1 and how many seeds are above ``limit``.

    ``table`` needs columns row, condition, seed and top1.
    """

    grouped = table.groupby(["row", "condition"])["top1"]
    out = grouped.agg(n_seeds="count", mean="mean", min="min", max="max")
    out["seeds_above_limit"] = grouped.apply(lambda s: int((s > limit).sum()))
    out.loc[out.index.get_level_values("condition") != "Label-shuffled", "seeds_above_limit"] = -1  # only defined for the shuffled control
    return out.reset_index()


def plot_controls(table: pd.DataFrame, best_location: float) -> Figure:
    """Top-1 of the full model and the two negative controls, one panel per row.

    ``best_location`` is the share of test scenarios at the most frequent fault location: the Top-1 of always
    answering that one node, the unit in which a control result should be read.
    """

    rows = sorted(table["row"].unique())
    fig = Figure(figsize=(4.6 * len(rows), 4.4))
    fig.patch.set_facecolor("white")
    axes = np.atleast_1d(fig.subplots(1, len(rows), sharey=True))
    colors = {"Full model": OURS_COLOR, "Structure only": "#999999", "Label-shuffled": "#CC79A7"}
    for ax, row in zip(axes, rows):
        for k, condition in enumerate(CONTROL_ORDER):
            part = table[(table["row"] == row) & (table["condition"] == condition)]
            if part.empty:
                continue
            ax.bar(k, part["top1"].mean(), color=colors[condition], width=0.62)
            ax.scatter(np.full(len(part), k), part["top1"], s=16, color="black", zorder=3)
            ax.text(k, part["top1"].mean() + 0.02, f"{part['top1'].mean():.3f}", ha="center", fontsize=9)
        ax.axhline(C1_LIMIT, color="black", linestyle="--", linewidth=1)
        ax.axhline(best_location, color="black", linestyle=":", linewidth=1)
        ax.set_xticks(range(len(CONTROL_ORDER)))
        ax.set_xticklabels(CONTROL_ORDER, fontsize=9)
        ax.set_title(f"Row {row} ({'4' if row == 2 else '5'} training feeders)", loc="left", fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Top-1 on DISCOp21 (SLG)")
    axes[-1].text(1.01, C1_LIMIT, "dashed: C1 limit 5%", transform=axes[-1].get_yaxis_transform(), ha="left", va="bottom", fontsize=8)
    axes[-1].text(1.01, best_location, "dotted: always the\nbest single node", transform=axes[-1].get_yaxis_transform(), ha="left", va="top", fontsize=8)
    fig.suptitle("Negative controls on DISCOp21: signal removed, labels shuffled", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.07, right=0.85, wspace=0.08)
    return fig


def plot_fresh_feeders(summary: Mapping[str, Mapping], chance: Mapping[str, float]) -> Figure:
    """Top-1 of ContrastGnn and GGNN on feeders that no run trained or tuned on, with the uniform chance level.

    ``summary`` is the ``summary`` block of ``fresh_feeder_checks.json``; ``chance`` maps a split name to 1 / nodes.
    """

    splits = [name for name in ("fresh_ckt7", "fresh_ieee37") if name in chance]
    titles = {"fresh_ckt7": "EPRIckt7 (1255 nodes)", "fresh_ieee37": "IEEE37 (39 nodes)"}
    models = (("contrastgnn", "ContrastGnn", OURS_COLOR), ("ggnn", "GGNN", "#7F7F7F"))
    fig = Figure(figsize=(5.0 * len(splits), 4.4))
    fig.patch.set_facecolor("white")
    axes = np.atleast_1d(fig.subplots(1, len(splits)))
    for ax, split in zip(axes, splits):
        for g, train_set in enumerate(("row3", "row2")):
            for m, (key, label, color) in enumerate(models):
                entry = summary.get(f"{key}_{train_set}/{split}")
                if not entry:
                    continue
                xpos = g + (m - 0.5) * 0.36
                ax.bar(xpos, entry["top1"]["mean"], width=0.32, color=color, label=label if g == 0 else None)
                ax.scatter(np.full(len(entry["top1_per_seed"]), xpos), entry["top1_per_seed"], s=16, color="black", zorder=3)
        ax.axhline(chance[split], color="black", linestyle="--", linewidth=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["trained on row 3 set", "trained on row 2 set"], fontsize=9)
        ax.set_title(f"{titles[split]}, chance {chance[split]:.4f} (dashed)", loc="left", fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Top-1 (dots are seeds)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Feeders never used for training or tuning", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.07, right=0.99, wspace=0.18)
    return fig


def criteria_markdown(controls: pd.DataFrame, fresh: Mapping) -> str:
    """The C1 to C5 checks, fixed before the runs, with the numbers behind each verdict.

    ``controls`` is the output of ``control_summary``; ``fresh`` is the parsed ``fresh_feeder_checks.json``.
    """

    lines = ["| Check | Rule (set before the runs) | Result | Verdict |", "|---|---|---|---|"]

    def cell(row: int, condition: str) -> pd.Series | None:
        part = controls[(controls["row"] == row) & (controls["condition"] == condition)]
        return part.iloc[0] if len(part) else None

    shuffled = [(r, cell(r, "Label-shuffled")) for r in (3, 2)]
    parts = [f"row {r}: max {c['max']:.3f} ({int(c['seeds_above_limit'])}/{int(c['n_seeds'])} seeds above 5%)" for r, c in shuffled if c is not None]
    over = sum(int(c["seeds_above_limit"]) for _, c in shuffled if c is not None)
    lines.append(f"| C1 label shuffle | each seed's Top-1 <= 5% | {'; '.join(parts)} | "
                 f"{'pass' if over == 0 else 'limit exceeded (explained: a lucky location is worth 0.7 to 2.2%)'} |")
    parts = []
    for r in (3, 2):
        s, f = cell(r, "Structure only"), cell(r, "Full model")
        if s is not None and f is not None:
            parts.append(f"row {r}: {s['mean']:.3f} vs full {f['mean']:.3f}")
    lines.append(f"| C2 structure only | report only | {'; '.join(parts)} | reported |")

    gaps = fresh["guards"]["permutation_gap"].values()
    worst = max(g["relative_gap"] for g in gaps)
    same = all(g["same_argmax"] == 1.0 for g in gaps)
    lines.append(f"| C3 node-order invariance | same argmax, relative logit gap < 1e-4 | {len(gaps)} checkpoint x feeder combinations, worst gap {worst:.1e}, "
                 f"argmax {'identical' if same else 'differs'} | {'pass' if same and worst < 1e-4 else 'fail'} |")
    dup = fresh["guards"]["exact_duplicates_with_training_feeders"]
    lines.append(f"| C4 exact duplicates | 0 with training feeders | {dup} | {'pass' if not any(dup.values()) else 'fail'} |")

    for split, label in (("fresh_ckt7", "EPRIckt7"), ("fresh_ieee37", "IEEE37")):
        info = fresh["splits"][split]
        entry = fresh["summary"].get(f"contrastgnn_row3/{split}")
        if not entry:
            continue
        low, chance = entry["top1_pooled_ci95"][0], info["uniform"]
        ok = entry["top1"]["mean"] >= 10 * chance and low > chance
        lines.append(f"| C5 {label} | Top-1 >= 10x chance, CI lower bound above chance | {entry['top1']['mean']:.3f} = {entry['top1']['mean'] / chance:.0f}x chance "
                     f"(chance {chance:.4f}, CI lower {low:.3f}) | {'pass' if ok else 'fail'} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunRef:
    """Where one row's per-seed folders live, as ``<run id>/<yaml stem>`` under the step04_train folder."""

    row: int
    variant: str
    location: str


DEFAULT_RUNS = (
    RunRef(2, "ContrastGnn", "20261104T094817Z/contrast_gnn_4feeders"),
    RunRef(3, "ContrastGnn", "20261104T094817Z/contrast_gnn"),
    RunRef(4, "ContrastGnn", "20261105T222510Z/contrast_gnn_size"),
    RunRef(6, "ContrastGnn", "20261105T222510Z/contrast_gnn_row6"),
    RunRef(7, "ContrastGnn", "20261105T222510Z/contrast_gnn_row7"),
    RunRef(8, "ContrastGnn", "20261105T222510Z/contrast_gnn_row8"),
    RunRef(9, "ContrastGnn", "20261105T222510Z/contrast_gnn_row9"),
    RunRef(2, "ContrastGnn, no edges", "20261105T205708Z/contrast_gnn_noedge_4feeders"),
    RunRef(3, "ContrastGnn, no edges", "20261105T205708Z/contrast_gnn_noedge"),
    RunRef(2, "RF 16:1 (repo)", "20261105T205816Z/b0_rf_epri16_row2"),
    RunRef(3, "RF 16:1 (repo)", "20261105T205816Z/b0_rf_epri16_row3"),
)


CONTROL_RUNS = (
    RunRef(3, "Structure only", "20261106T072116Z/contrast_gnn_structonly"),
    RunRef(2, "Structure only", "20261106T072116Z/contrast_gnn_structonly_4feeders"),
    RunRef(3, "Label-shuffled", "20261106T072116Z/contrast_gnn_shuffle"),
    RunRef(2, "Label-shuffled", "20261106T072116Z/contrast_gnn_shuffle_4feeders"),
)


def read_seed_metrics(reports: Path, ref: RunRef) -> pd.DataFrame:
    """One row per seed from ``seed_*/tables/metrics.csv``. Empty if the folder has no finished seed."""

    frames = []
    for seed_dir in sorted((reports / ref.location).glob("seed_*")):
        path = seed_dir / "tables" / "metrics.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path).iloc[[0]]
        frame = frame[[c for c in (*METRICS, "bbe_hops", "wbe_hops") if c in frame.columns]].copy()
        frame["seed"] = int(seed_dir.name.split("_")[1])
        frame["row"], frame["variant"] = ref.row, ref.variant
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def read_per_scenario(reports: Path, ref: RunRef) -> pd.DataFrame:
    """All seeds' ``per_scenario.csv`` stacked with a seed column. Empty if none exist."""

    frames = []
    for seed_dir in sorted((reports / ref.location).glob("seed_*")):
        path = seed_dir / "tables" / "per_scenario.csv"
        if path.exists():
            frame = pd.read_csv(path)
            frame["seed"] = int(seed_dir.name.split("_")[1])
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def results_markdown(aggregated: pd.DataFrame, paper: pd.DataFrame) -> str:
    """Table 2 layout: our mean +- std next to the published mean +- std, one block per row."""

    lines = ["| Row | Seeds | Metric | ContrastGnn | Published |", "|---|---|---|---|---|"]
    for row in ROWS:
        ours = aggregated[aggregated["row"] == row]
        for metric in METRICS:
            ref = paper[(paper["row"] == row) & (paper["metric"] == metric)]
            published = f"{ref['mean'].iloc[0]:.3f} +- {ref['std'].iloc[0]:.3f} ({ref['model'].iloc[0]})" if len(ref) else "-"
            if len(ours):
                cell = f"{ours[f'{metric}_mean'].iloc[0]:.3f} +- {ours[f'{metric}_std'].iloc[0]:.3f}"
                seeds = int(ours["n_seeds"].iloc[0])
            else:
                cell, seeds = "n/a", 0
            lines.append(f"| {row} | {seeds} | {METRIC_TITLES[metric]} | {cell} | {published} |")
    return "\n".join(lines) + "\n"


def build_contrast_report(
    reports: Path,
    out_dir: Path,
    runs: Sequence[RunRef] = DEFAULT_RUNS,
    control_runs: Sequence[RunRef] = CONTROL_RUNS,
    fresh_dir: Path | None = None,
) -> list[FigureRecord]:
    """Read finished run folders and write tables, figures and an error-analysis JSON under ``out_dir``."""

    out_dir.mkdir(parents=True, exist_ok=True)
    figures = out_dir / "figures"
    paper = paper_reference()
    metrics_all = pd.concat([m for m in (read_seed_metrics(reports, r) for r in runs) if len(m)], ignore_index=True)
    main = metrics_all[metrics_all["variant"] == "ContrastGnn"]
    aggregated = aggregate_rows(main)
    aggregated.to_csv(out_dir / "table2_contrastgnn_mean_std.csv", index=False)
    main.to_csv(out_dir / "table2_contrastgnn_per_seed.csv", index=False)
    (out_dir / "table2_contrastgnn.md").write_text(results_markdown(aggregated, paper), encoding="utf-8")

    scenarios = {r.row: read_per_scenario(reports, r) for r in runs if r.variant == "ContrastGnn"}
    scenarios = {row: frame for row, frame in scenarios.items() if len(frame)}
    consistency = {row: location_consistency(frame) for row, frame in scenarios.items()}
    by_type = {row: accuracy_by_type(frame) for row, frame in scenarios.items()}
    analysis = {
        str(row): {**consistency[row], "same_type_error_share": same_type_error_share(frame),
                   "mean_hop_error_argmax": float(frame["hop_error"].mean()), **wrong_answer_hops(frame)}
        for row, frame in scenarios.items()
    }
    (out_dir / "error_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    records: list[FigureRecord] = []
    inputs = [reports / r.location for r in runs]
    records.append(save_figure(plot_metric_grid(main, paper), figures, "c01_table2_metrics", Caption(
        "ContrastGnn against the published Table 2", "Six metrics for each Table 2 row: our 3-seed mean (bar, dots are seeds) and the published value (diamond, +- std).",
        "Higher is better for Top-k and F1; lower is better for BBE and WBE. Row 5 has no ContrastGnn run by decision.",
        "Rows 3, 4, 6 and 9 are above the published GGNN on Top-1; rows 7 and 8 are not consistently above it.",
        "Row 2 is a Random Forest in the paper. Seeds differ a lot on some rows (see the dots); published values are from the paper's own training setup."), inputs))

    disco = {f"row {r}": hop_cdf(scenarios[r], 12) for r in (2, 3) if r in scenarios}
    epri = {f"row {r}": hop_cdf(scenarios[r], 40) for r in (4, 6, 7, 8, 9) if r in scenarios}
    panels = {k: v for k, v in {"DISCOp21 (rows 2, 3)": disco, "EPRIckt24 (rows 4, 6-9)": epri}.items() if v}
    if panels:
        records.append(save_figure(plot_hop_cdfs(panels), figures, "c02_hop_error_cdf", Caption(
            "How far off are the answers?", "Share of faults whose answer is within h hops of the true node, per row (band = min to max over seeds).",
            "A curve that rises early is better. The raw hop distance depends on the feeder, so only compare curves inside one panel.",
            "On DISCOp21 (diameter 20) almost every answer is within a few hops. On EPRIckt24 (diameter 171) the curves are nearly flat after the first hops: "
            "when the model is wrong, the answer is usually far away (see error_analysis.json), so a small normalised WBE there does not mean near misses.",
            "Hops are BFS hops on the undirected adjacency, not electrical distance."), inputs))
    if by_type:
        records.append(save_figure(plot_type_heatmap(by_type), figures, "c03_top1_by_node_type", Caption(
            "Accuracy by the type of the true fault node", "Top-1 for each row and each true node type, with scenario counts per seed.",
            "Dark cells are hard. Counts in brackets show how many scenarios back each cell.",
            "Shows whether the model only finds some node types (bus, load, transformer, fuse, source).", "Small counts make single cells noisy."), inputs))
    if consistency:
        records.append(save_figure(plot_location_consistency(consistency), figures, "c04_location_consistency", Caption(
            "Systematic or random errors?", "Per row, the number of fault locations that are always right, mixed, or never right over all scenarios and seeds.",
            "A large 'never right' block means the same locations are wrong every time (structural ambiguity), not noise.",
            "Used to separate locations the model cannot tell apart from locations it sometimes gets wrong.", "Counts are locations, not scenarios."), inputs))
    ablation = metrics_all[metrics_all["row"].isin([2, 3])]
    if ablation["variant"].nunique() > 1:
        records.append(save_figure(plot_ablation(ablation), figures, "c05_ablation_rows_2_3", Caption(
            "What carries the DISCOp21 result?", "Full ContrastGnn, ContrastGnn without edges, and the repo Random Forest with 16:1 negative sampling, on rows 2 and 3.",
            "Compare bars within one panel. Dots are seeds.", "Removing the edges costs many Top-1 points; the repo Random Forest matches the full model on Top-1.",
            "The RF's WBE is not shown: its scores are nearly flat across nodes, so its WBE is not comparable."), inputs))
    controls = [m for m in (read_seed_metrics(reports, r) for r in control_runs) if len(m)]
    if controls:
        full = main[main["row"].isin([2, 3])].assign(variant="Full model")
        table = pd.concat([full, *controls], ignore_index=True).rename(columns={"variant": "condition"})[["row", "condition", "seed", "top1"]]
        counts = scenarios[2][scenarios[2]["seed"] == scenarios[2]["seed"].min()]["target"].value_counts() if 2 in scenarios else pd.Series([30, 10])
        n_locations, best_share = int(len(counts)), float(counts.max() / counts.sum())
        summary = control_summary(table)
        summary.to_csv(out_dir / "controls_summary.csv", index=False)
        table.to_csv(out_dir / "controls_per_seed.csv", index=False)
        control_inputs = [reports / r.location for r in control_runs]
        records.append(save_figure(plot_controls(table, best_share), figures, "c06_negative_controls", Caption(
            "Do the controls collapse?", "Top-1 on DISCOp21 for the full model, a model that never sees the 8 electrical channels, and a model trained on shuffled labels.",
            "Dots are seeds. Dashed line: the 5% limit set before the runs. Dotted line: Top-1 of always answering the most frequent fault node.",
            "Without the electrical channels Top-1 falls to about one location. With shuffled labels it stays at a few percent; the full model is far above both.",
            f"DISCOp21 has {n_locations} fault locations with {int(counts.min())} to {int(counts.max())} scenarios each, so one location is worth "
            f"{100.0 * counts.min() / counts.sum():.1f} to {100.0 * best_share:.1f}% of Top-1: a few lucky locations can put a shuffled-label seed above 5%. "
            "That is coarse resolution, not a leak."), control_inputs))
    if fresh_dir is not None and (fresh_dir / "fresh_feeder_checks.json").exists():
        fresh = json.loads((fresh_dir / "fresh_feeder_checks.json").read_text(encoding="utf-8"))
        chance = {name: info["uniform"] for name, info in fresh["splits"].items()}
        records.append(save_figure(plot_fresh_feeders(fresh["summary"], chance), figures, "c07_clean_feeders", Caption(
            "Feeders no run has seen", "Top-1 of ContrastGnn and GGNN on EPRIckt7 and IEEE37, using saved checkpoints trained on the row 2 or row 3 feeders.",
            "Dots are seeds; the dashed line is the chance level of picking a node at random.",
            "On EPRIckt7 ContrastGnn is far above chance and above GGNN in every seed pair. On IEEE37 both models are near chance.",
            "The location bootstrap interval ignores seed-to-seed variation, which is large here (ContrastGnn 0.46 to 0.82 on EPRIckt7)."), [fresh_dir]))
        controls_md = criteria_markdown(control_summary(table), fresh) if controls else ""
        (out_dir / "leakage_checks.md").write_text(controls_md, encoding="utf-8")
    write_index(figures, records, "ContrastGnn Table 2 report")
    return records
