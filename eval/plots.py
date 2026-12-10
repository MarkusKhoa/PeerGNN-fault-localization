"""Pure plotting functions for P4REST figures.

Every function takes plain pandas/numpy inputs and returns a ``matplotlib.figure.Figure``.
Nothing here reads files, trains models or touches pyplot global state, so the functions
are easy to test and safe to import from training code. Orchestration (reading report
tables, writing PNG/SVG and captions) lives in ``eval/figure_jobs.py``.
"""

from __future__ import annotations

from collections import deque
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

# Okabe-Ito colour-blind-safe palette. One colour per node type, reused in every figure.
NODE_TYPE_NAMES: dict[int, str] = {
    0: "Bus",
    1: "Energy meter",
    2: "Load",
    3: "Monitor",
    4: "Voltage source",
    5: "Transformer",
    6: "Capacitor control",
    7: "Capacitor",
    8: "Reactor",
    9: "Regulator control",
    10: "Fuse",
}
NODE_TYPE_COLORS: dict[int, str] = {
    0: "#0072B2",  # Bus: blue
    1: "#999999",
    2: "#E69F00",  # Load: orange
    3: "#56B4E9",
    4: "#000000",  # Voltage source: black
    5: "#009E73",  # Transformer: green
    6: "#CC79A7",
    7: "#F0E442",
    8: "#8C564B",
    9: "#7F7F7F",
    10: "#D55E00",  # Fuse: vermillion
}
TRUE_COLOR = "#D55E00"
PRED_COLOR = "#0072B2"
TRAIN_COLOR = "#4C78A8"
MODEL_COLORS = {"B0 random forest": "#009E73", "B1 GGNN": "#0072B2"}
REFERENCE_MARKER = "D"

FEEDER_ORDER = ["IEEE34", "IEEE37", "IEEE123", "DISCOp21", "DISCOp23", "IEEElv", "EPRIckt5", "EPRIckt7", "EPRIckt24"]


def ordered_feeders(names) -> list[str]:
    """Known feeders in the canonical small-to-large order, then any unknown names sorted.

    Unknown names are kept so a new feeder never silently disappears from a figure.
    """

    unique = set(names)
    known = [f for f in FEEDER_ORDER if f in unique]
    return known + sorted(unique - set(known))


def _style(fig: Figure) -> None:
    fig.patch.set_facecolor("white")


def _type_color(code: int) -> str:
    return NODE_TYPE_COLORS.get(int(code), "#BBBBBB")


def _type_name(code: int) -> str:
    return NODE_TYPE_NAMES.get(int(code), f"type {int(code)}")


def _wrap(text: str, width: int) -> str:
    words, line, out = text.split(), "", []
    for word in words:
        if line and len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Toy feeder used by the beginner figures (F0, F1). Purely synthetic.
# ---------------------------------------------------------------------------

_TOY_EDGES: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6),
    (2, 7), (7, 8), (8, 9), (7, 10), (10, 11),
]
_TOY_POS: dict[int, tuple[float, float]] = {
    0: (0.0, 0.0), 1: (1.0, 0.0), 2: (2.0, 0.0), 3: (3.0, 0.4), 4: (4.0, 0.4),
    5: (5.0, 0.9), 6: (5.0, -0.1), 7: (3.0, -0.8), 8: (4.0, -0.5), 9: (5.0, -0.5),
    10: (4.0, -1.2), 11: (5.0, -1.2),
}
_TOY_TYPES: dict[int, int] = {
    0: 4, 1: 0, 2: 5, 3: 0, 4: 10, 5: 2, 6: 2, 7: 0, 8: 5, 9: 2, 10: 10, 11: 2,
}


def toy_feeder() -> tuple[dict[int, tuple[float, float]], list[tuple[int, int]], dict[int, int]]:
    """Return (positions, edges, node types) of the 12-node synthetic feeder."""

    return dict(_TOY_POS), list(_TOY_EDGES), dict(_TOY_TYPES)


def bfs_hops(edges: Sequence[tuple[int, int]], source: int, n_nodes: int) -> np.ndarray:
    """Hop distance from ``source`` on an undirected edge list. Unreachable is -1."""

    neighbours: list[list[int]] = [[] for _ in range(n_nodes)]
    for a, b in edges:
        neighbours[a].append(b)
        neighbours[b].append(a)
    hops = np.full(n_nodes, -1, dtype=int)
    hops[source] = 0
    queue: deque[int] = deque([source])
    while queue:
        node = queue.popleft()
        for other in neighbours[node]:
            if hops[other] < 0:
                hops[other] = hops[node] + 1
                queue.append(other)
    return hops


def _draw_graph(
    ax,
    pos: Mapping[int, tuple[float, float]],
    edges: Sequence[tuple[int, int]],
    colors: Mapping[int, str],
    *,
    node_size: float = 260,
    edge_color: str = "#888888",
    edge_width: float = 1.6,
    labels: bool = True,
    ring: Mapping[int, str] | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> None:
    for a, b in edges:
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=edge_color, lw=edge_width, zorder=1)
    nodes = sorted(pos)
    ax.scatter(
        [pos[n][0] for n in nodes], [pos[n][1] for n in nodes],
        s=node_size, c=[colors[n] for n in nodes], edgecolors="white", linewidths=1.2, zorder=3,
    )
    if ring:
        for node, color in ring.items():
            ax.scatter([pos[node][0]], [pos[node][1]], s=node_size * 2.6, facecolors="none",
                       edgecolors=color, linewidths=2.6, zorder=4)
    if labels:
        for n in nodes:
            ax.text(pos[n][0], pos[n][1], str(n), ha="center", va="center", fontsize=7.5,
                    color="white", fontweight="bold", zorder=5)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------------------
# F0 and F1: beginner figures
# ---------------------------------------------------------------------------


def plot_glossary() -> Figure:
    """F0: one picture that defines the task and the metrics on a toy feeder."""

    pos, edges, types = toy_feeder()
    fault, guess = 9, 7
    hops = bfs_hops(edges, fault, len(pos))
    fig = Figure(figsize=(12.5, 6.6))
    _style(fig)
    ax = fig.add_axes((0.02, 0.14, 0.60, 0.72))
    colors = {n: _type_color(t) for n, t in types.items()}
    _draw_graph(ax, pos, edges, colors, ring={fault: TRUE_COLOR, guess: PRED_COLOR},
                xlim=(-0.4, 7.0), ylim=(-2.2, 1.8))
    ax.set_title("A radial feeder is a tree: power flows out from the substation (node 0)",
                 fontsize=11.5, loc="left", pad=8)
    ax.annotate("true fault node", xy=pos[fault], xytext=(5.5, -0.25), fontsize=10, color=TRUE_COLOR,
                arrowprops=dict(arrowstyle="->", color=TRUE_COLOR), fontweight="bold")
    ax.annotate("model's best guess\n(top-1 prediction)", xy=pos[guess], xytext=(1.0, -1.9), fontsize=10,
                color=PRED_COLOR, arrowprops=dict(arrowstyle="->", color=PRED_COLOR), fontweight="bold")
    ax.annotate("node = a piece of equipment\n(bus, load, transformer, fuse ...)", xy=pos[3], xytext=(0.0, 1.25),
                fontsize=9.5, arrowprops=dict(arrowstyle="->", color="#555555"))
    ax.annotate("edge = a line or connection", xy=((pos[1][0] + pos[2][0]) / 2, 0.0), xytext=(0.0, -0.9),
                fontsize=9.5, arrowprops=dict(arrowstyle="->", color="#555555"))
    handles = [Patch(color=NODE_TYPE_COLORS[t], label=NODE_TYPE_NAMES[t]) for t in (4, 0, 5, 10, 2)]
    ax.legend(handles=handles, title="node type", loc="upper left", fontsize=9, title_fontsize=9.5,
              frameon=False, bbox_to_anchor=(0.0, -0.01), ncol=5)

    txt = fig.add_axes((0.64, 0.03, 0.35, 0.86))
    txt.axis("off")
    hop_err = int(hops[guess])
    lines = [
        ("The task", "Given voltage and current readings at every node after a fault, score every node. "
                     "The highest score is the model's answer."),
        ("hop", "One step along an edge. Distance between two nodes = number of hops."),
        ("Top-1", "Share of faults where the best-scoring node is exactly the faulty node."),
        ("Top-3 / Top-5", "Same, but the true node may be among the 3 or 5 best-scoring nodes."),
        ("BBE (best-guess error)", f"Hops between the best guess and the truth. Here: node {guess} vs "
                                   f"node {fault} = {hop_err} hops."),
        ("WBE (weighted error)", "Same, but averaged over all nodes using the model's scores as weights. "
                                 "Low WBE with low Top-1 means 'right region, wrong node'."),
        ("diameter", "Longest shortest path in the feeder. Errors are divided by it (BBE_norm, WBE_norm) "
                     "to compare feeders of different size."),
    ]
    y = 0.99
    for head, body in lines:
        txt.text(0.0, y, head, fontsize=10.5, fontweight="bold", va="top")
        wrapped = _wrap(body, 50)
        txt.text(0.0, y - 0.04, wrapped, fontsize=9.5, va="top", color="#222222")
        y -= 0.04 + 0.036 * (wrapped.count("\n") + 1) + 0.028
    fig.suptitle("Fault localization on a feeder in one picture (synthetic 12-node example)",
                 x=0.02, ha="left", fontsize=13, fontweight="bold")
    return fig


def message_passing_counts(max_steps: int = 5, target: int = 9) -> list[int]:
    """Number of toy-feeder nodes within t hops of ``target`` for t = 0..max_steps."""

    _, edges, _ = toy_feeder()
    hops = bfs_hops(edges, target, len(_TOY_POS))
    return [int(((hops >= 0) & (hops <= step)).sum()) for step in range(max_steps + 1)]


def plot_message_passing_steps(max_steps: int = 5, target: int = 9) -> Figure:
    """F1: how a node's view grows with message-passing steps, and why it gets crowded.

    For a chosen node, shade every node whose information can have reached it after t
    steps (its t-hop neighbourhood). The count is the number of nodes that must be
    squeezed into one fixed-size vector.
    """

    pos, edges, _ = toy_feeder()
    n_nodes = len(pos)
    hops = bfs_hops(edges, target, n_nodes)
    n_panels = max_steps + 1
    fig = Figure(figsize=(2.9 * n_panels, 3.9))
    _style(fig)
    axes = fig.subplots(1, n_panels)
    base = "#DDDDDD"
    reach = "#E69F00"
    counts = message_passing_counts(max_steps, target)
    for step, ax in enumerate(axes):
        within = {n for n in range(n_nodes) if 0 <= hops[n] <= step}
        colors = {n: (reach if n in within else base) for n in range(n_nodes)}
        _draw_graph(ax, pos, edges, colors, node_size=150, labels=False, ring={target: PRED_COLOR},
                    xlim=(-0.4, 5.6), ylim=(-1.6, 1.3))
        ax.set_title(f"after {step} step{'s' if step != 1 else ''}", fontsize=10.5)
        ax.text(0.5, -0.02, f"{counts[step]} node{'s' if counts[step] != 1 else ''} feed\nthis one vector",
                transform=ax.transAxes, ha="center", va="top", fontsize=9.5)
    fig.suptitle(
        "Why long chains of message passing get crowded: the circled node must summarise a growing\n"
        f"neighbourhood in a fixed-size vector ({' → '.join(str(c) for c in counts)} nodes)",
        x=0.01, ha="left", fontsize=11.5, fontweight="bold",
    )
    fig.legend(handles=[Patch(color=reach, label="information has had time to reach the circled node"),
                        Patch(color=base, label="not reached yet")],
               loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(top=0.74, bottom=0.16, left=0.01, right=0.99, wspace=0.04)
    return fig


# ---------------------------------------------------------------------------
# F2, F3, F4: results
# ---------------------------------------------------------------------------


def plot_metric_dots(
    runs: pd.DataFrame,
    references: pd.DataFrame,
    *,
    ylabel: str,
    title: str,
) -> Figure:
    """F2: mean bar per (feeder, method) with one dot per seed and a diamond for published values.

    ``runs`` needs columns: feeder, method, seed, value.
    ``references`` needs columns: feeder, method, value (published numbers; may be empty).
    """

    present = set(runs["feeder"]) | set(references["feeder"] if len(references) else [])
    feeders = ordered_feeders(present)
    methods = list(dict.fromkeys(list(runs["method"]) + (list(references["method"]) if len(references) else [])))
    width = 0.8 / max(len(methods), 1)
    top = float(max(runs["value"].max(), references["value"].max() if len(references) else 0.0))
    fig = Figure(figsize=(max(6.5, 3.4 * len(feeders)), 4.9))
    _style(fig)
    ax = fig.subplots()
    rng = np.random.default_rng(0)

    def x_of(i: int, j: int) -> float:
        return i + (j - (len(methods) - 1) / 2) * width

    for j, method in enumerate(methods):
        color = MODEL_COLORS.get(method, "#777777")
        for i, feeder in enumerate(feeders):
            vals = runs[(runs["feeder"] == feeder) & (runs["method"] == method)]["value"].to_numpy(float)
            if vals.size == 0:
                continue
            x = x_of(i, j)
            ax.bar(x, vals.mean(), width=width * 0.9, color=color, alpha=0.35, zorder=2)
            ax.scatter(x + rng.uniform(-0.06, 0.06, vals.size), vals, s=34, color=color,
                       edgecolors="white", linewidths=0.8, zorder=4)
            ax.text(x, vals.max() + 0.03 * top, f"{vals.mean():.2f}", ha="center",
                    fontsize=8.5, color=color, fontweight="bold")
    for _, row in references.iterrows():
        if row["feeder"] not in feeders:
            continue
        j = methods.index(row["method"]) if row["method"] in methods else 0
        ax.scatter([x_of(feeders.index(row["feeder"]), j)], [row["value"]], marker=REFERENCE_MARKER, s=70,
                   color="white", edgecolors="black", linewidths=1.6, zorder=5)
    ax.set_xticks(range(len(feeders)), feeders)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, top * 1.18)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(color=MODEL_COLORS.get(m, "#777777"), alpha=0.6, label=m) for m in methods]
    handles += [Line2D([], [], marker="o", ls="", color="#555555", label="one seed"),
                Line2D([], [], marker=REFERENCE_MARKER, ls="", mfc="white", mec="black", mew=1.6,
                       color="black", label="Chen et al. 2026 (published)")]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=len(handles))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.2, top=0.9)
    return fig


def plot_selected_depth(table: pd.DataFrame) -> Figure:
    """F3: chosen unroll depth T per seed against the Top-1 it produced.

    ``table`` needs columns: experiment, seed, T, top1.
    """

    experiments = list(dict.fromkeys(table["experiment"]))
    fig = Figure(figsize=(5.8 * len(experiments), 4.6))
    _style(fig)
    axes = np.atleast_1d(fig.subplots(1, len(experiments), sharey=True))
    for ax, name in zip(axes, experiments):
        sub = table[table["experiment"] == name].sort_values("seed")
        ax.scatter(sub["T"], sub["top1"], s=120, color=MODEL_COLORS["B1 GGNN"], zorder=3)
        for _, row in sub.iterrows():
            ax.annotate(f"seed {int(row['seed'])}\nTop-1 {row['top1']:.2f}", (row["T"], row["top1"]),
                        textcoords="offset points", xytext=(8, 6), fontsize=9)
        ax.set_xscale("log", base=2)
        ts = sorted(set(sub["T"].astype(int)))
        ax.set_xticks(ts, [str(t) for t in ts])
        ax.minorticks_off()
        ax.set_xlabel("selected unroll depth T (validation grid: 4, 8, 16, 32)")
        ax.set_title(name, fontsize=11)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.3, y=0.25)
    axes[0].set_ylabel("Top-1 on the held-out feeder")
    fig.suptitle("Validation did not settle on one depth across seeds", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.16, left=0.08, right=0.98)
    return fig


def plot_coverage(coverage: pd.DataFrame) -> Figure:
    """F4: share of faults located within r hops, one thin line per seed.

    ``coverage`` needs columns: experiment, seed, radius, coverage.
    """

    experiments = list(dict.fromkeys(coverage["experiment"]))
    fig = Figure(figsize=(5.6 * len(experiments), 4.6))
    _style(fig)
    axes = np.atleast_1d(fig.subplots(1, len(experiments), sharey=True))
    for ax, name in zip(axes, experiments):
        sub = coverage[coverage["experiment"] == name]
        for seed, grp in sub.groupby("seed"):
            grp = grp.sort_values("radius")
            ax.plot(grp["radius"], grp["coverage"], marker="o", lw=1.6, alpha=0.85, label=f"seed {int(seed)}")
        mean = sub.groupby("radius")["coverage"].mean()
        ax.plot(mean.index, mean.values, color="black", lw=2.6, label="mean", zorder=5)
        ax.set_xticks(sorted(set(sub["radius"].astype(int))))
        ax.set_xlabel("allowed error r (hops)")
        ax.set_title(name, fontsize=11)
        ax.set_ylim(0, 1.0)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    axes[0].set_ylabel("share of faults located within r hops")
    fig.suptitle("Is the model wrong by a little or by a lot? Coverage within r hops",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.16, left=0.08, right=0.98)
    return fig


# ---------------------------------------------------------------------------
# F10 to F13: data audit and protocol
# ---------------------------------------------------------------------------


def non_bus_share(label_counts: pd.DataFrame) -> float:
    """Percent of scenarios whose label is not a Bus (type 0), over all rows."""

    total = float(label_counts["n_scenarios"].sum())
    bus = float(label_counts.loc[label_counts["node_type"] == 0, "n_scenarios"].sum())
    return 100.0 * (1.0 - bus / total)


def plot_label_types(label_counts: pd.DataFrame) -> Figure:
    """F10: what kind of equipment the fault labels point at, per feeder.

    ``label_counts`` needs columns: feeder, node_type, n_scenarios.
    """

    feeders = ordered_feeders(label_counts["feeder"])
    pivot = label_counts.pivot_table(index="feeder", columns="node_type", values="n_scenarios",
                                     aggfunc="sum", fill_value=0).reindex(feeders)
    share = pivot.div(pivot.sum(axis=1), axis=0) * 100.0
    fig = Figure(figsize=(10.8, 5.0))
    _style(fig)
    ax = fig.subplots()
    left = np.zeros(len(feeders))
    for code in sorted(share.columns, key=lambda c: (c != 0, c)):
        ax.barh(range(len(feeders)), share[code].to_numpy(), left=left, color=_type_color(code),
                label=_type_name(code), edgecolor="white", linewidth=0.6)
        left += share[code].to_numpy()
    ax.set_yticks(range(len(feeders)), feeders)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of fault scenarios whose label is this equipment type (%)")
    ax.set_title(f"Most fault labels are not buses: {non_bus_share(label_counts):.1f}% overall (all fault types)",
                 loc="left", fontsize=12.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5), title="label type")
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.12, right=0.82, bottom=0.14, top=0.9)
    return fig


def plot_split_sizes(splits: pd.DataFrame, *, split_names: Sequence[str] | None = None) -> Figure:
    """F11: scenarios per feeder in each split, train vs test.

    ``splits`` needs columns: split, role, feeder, n_scenarios.
    """

    names = list(split_names) if split_names else list(dict.fromkeys(splits["split"]))
    fig = Figure(figsize=(5.4 * len(names), 4.9))
    _style(fig)
    axes = np.atleast_1d(fig.subplots(1, len(names)))
    for ax, name in zip(axes, names):
        sub = splits[splits["split"] == name].reset_index(drop=True)
        colors = [TRAIN_COLOR if r == "train" else TRUE_COLOR for r in sub["role"]]
        ax.barh(range(len(sub)), sub["n_scenarios"], color=colors)
        ax.set_yticks(range(len(sub)), sub["feeder"])
        ax.invert_yaxis()
        top = float(sub["n_scenarios"].max())
        for i, v in enumerate(sub["n_scenarios"]):
            ax.text(v + top * 0.015, i, f"{int(v):,}", va="center", fontsize=8.5)
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("scenarios")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, top * 1.22)
    fig.suptitle("Which feeders are used for training and which one is held out", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.legend(handles=[Patch(color=TRAIN_COLOR, label="train"), Patch(color=TRUE_COLOR, label="test (unseen feeder)")],
               loc="lower center", ncol=2, frameon=False, fontsize=9.5)
    fig.subplots_adjust(top=0.84, bottom=0.2, left=0.1, right=0.98, wspace=0.5)
    return fig


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance between two histograms (normalised internally)."""

    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum()
    q = q / q.sum()
    return float(0.5 * np.abs(p - q).sum())


def structure_shift_scores(
    type_counts: Mapping[str, Mapping[int, int]],
    degree_counts: Mapping[str, np.ndarray],
    *,
    train: Sequence[str],
    test: Sequence[str],
) -> pd.DataFrame:
    """Total-variation distance of each test feeder to the node-pooled train feeders.

    ``type_counts[feeder]`` maps node-type code to number of nodes.
    ``degree_counts[feeder]`` is a histogram of node degrees (index = degree).
    """

    pooled_types: dict[int, int] = {}
    for f in train:
        for code, n in type_counts[f].items():
            pooled_types[code] = pooled_types.get(code, 0) + int(n)
    size = max(len(degree_counts[f]) for f in list(train) + list(test))
    pooled_degree = np.zeros(size)
    for f in train:
        pooled_degree[: len(degree_counts[f])] += degree_counts[f]
    rows = []
    for f in test:
        codes = sorted(set(pooled_types) | set(type_counts[f]))
        tv_type = total_variation(
            np.array([type_counts[f].get(c, 0) for c in codes]),
            np.array([pooled_types.get(c, 0) for c in codes]),
        )
        own = np.zeros(size)
        own[: len(degree_counts[f])] = degree_counts[f]
        rows.append({"feeder": f, "type_mix_shift": tv_type, "degree_shift": total_variation(own, pooled_degree)})
    return pd.DataFrame(rows)


def plot_structure_shift(
    type_counts: Mapping[str, Mapping[int, int]],
    degree_counts: Mapping[str, np.ndarray],
    diameters: Mapping[str, int],
    *,
    train: Sequence[str],
    test: Sequence[str],
    shift: pd.DataFrame,
) -> Figure:
    """F12: do the test feeders look like the training feeders locally?

    Left: node-type mix per feeder. Middle: degree distribution. Right: diameter.
    """

    order = ordered_feeders([f for f in type_counts if f in train or f in test])
    fig = Figure(figsize=(14.5, 5.6))
    _style(fig)
    ax_t, ax_d, ax_h = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.5, 1.1, 0.8]})
    codes = sorted({c for f in order for c in type_counts[f]}, key=lambda c: (c != 0, c))
    left = np.zeros(len(order))
    for code in codes:
        vals = np.array([100.0 * type_counts[f].get(code, 0) / sum(type_counts[f].values()) for f in order])
        ax_t.barh(range(len(order)), vals, left=left, color=_type_color(code), label=_type_name(code),
                  edgecolor="white", linewidth=0.5)
        left += vals
    ax_t.set_yticks(range(len(order)), [f"{f} ({'test' if f in test else 'train'})" for f in order])
    ax_t.invert_yaxis()
    ax_t.set_xlabel("share of nodes (%)")
    ax_t.set_title("Node-type mix", loc="left", fontsize=11.5, fontweight="bold")
    ax_t.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    for _, row in shift.iterrows():
        if row["feeder"] in order:
            ax_t.text(101, order.index(row["feeder"]), f"TV {row['type_mix_shift']:.2f}", va="center",
                      fontsize=8.5, color=TRUE_COLOR, fontweight="bold")
    ax_t.set_xlim(0, 114)

    for f in order:
        deg = np.asarray(degree_counts[f], dtype=float)
        style = dict(lw=2.8, color=TRUE_COLOR) if f in test else dict(lw=1.4, color=TRAIN_COLOR, alpha=0.7)
        ax_d.step(range(len(deg)), np.cumsum(deg / deg.sum()), where="post", label=f, **style)
    ax_d.set_xlim(0, 8)
    ax_d.set_ylim(0, 1.02)
    ax_d.set_xlabel("node degree d (number of neighbours)")
    ax_d.set_ylabel("share of nodes with degree ≤ d")
    ax_d.set_title("Local connectivity", loc="left", fontsize=11.5, fontweight="bold")
    ax_d.legend(frameon=False, fontsize=8, loc="lower right")
    ax_d.grid(alpha=0.25)
    ax_d.spines[["top", "right"]].set_visible(False)

    ax_h.barh(range(len(order)), [diameters[f] for f in order],
              color=[TRUE_COLOR if f in test else TRAIN_COLOR for f in order])
    ax_h.set_yticks(range(len(order)), order)
    ax_h.invert_yaxis()
    ax_h.set_xlabel("diameter (hops)")
    ax_h.set_title("Longest path", loc="left", fontsize=11.5, fontweight="bold")
    for i, f in enumerate(order):
        ax_h.text(diameters[f] + 2, i, str(diameters[f]), va="center", fontsize=8.5)
    ax_h.set_xlim(right=max(diameters[f] for f in order) * 1.18)
    ax_h.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Do the held-out feeders (orange) look like the training feeders (blue)?\n"
                 "TV = distance between a test feeder's node-type mix and the pooled training mix "
                 "(0 = identical, 1 = nothing in common)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(top=0.82, bottom=0.27, left=0.12, right=0.98, wspace=0.45)
    return fig


def plot_ieee37_permutation(
    slg_types: np.ndarray,
    other_types: np.ndarray,
    *,
    other_label: str,
    duplicate_groups: int,
    duplicate_total: int,
    duplicate_label: str,
) -> Figure:
    """F13: the IEEE37 node-type permutation and the exact-copy scenarios.

    Left: node-type code per node index in the SLG file and in another fault file.
    Right: how many scenarios of the duplicated file are exact copies.
    """

    slg = np.asarray(slg_types).astype(int).ravel()
    other = np.asarray(other_types).astype(int).ravel()
    differing = np.flatnonzero(slg != other)
    n = len(slg)
    fig = Figure(figsize=(13.5, 4.9))
    _style(fig)
    ax = fig.add_axes((0.07, 0.22, 0.58, 0.54))
    for row, vec in enumerate((slg, other)):
        for i, code in enumerate(vec):
            ax.add_patch(Rectangle((i, -row + 0.05), 0.92, 0.9, facecolor=_type_color(code),
                                   edgecolor="white", linewidth=1.0))
    for i in differing:
        ax.plot([i + 0.46, i + 0.46], [-1.05, 1.05], color="black", lw=1.2, ls=":")
    ax.set_xlim(-0.2, n + 0.2)
    ax.set_ylim(-1.15, 1.15)
    ax.set_yticks([0.5, -0.5], ["SLG file", f"{other_label} file"])
    ax.set_xticks(np.arange(0, n, 2) + 0.46, [str(i) for i in range(0, n, 2)], fontsize=8)
    ax.set_xlabel(f"node index (0 to {n - 1})")
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.text(0.07, 0.88, f"IEEE37: {len(differing)} of {n} node-type codes differ between the SLG and "
                         f"{other_label} files (dotted lines)", fontsize=11.5, fontweight="bold")
    present = sorted(set(slg.tolist()) | set(other.tolist()))
    ax.legend(handles=[Patch(color=_type_color(c), label=_type_name(c)) for c in present],
              frameon=False, fontsize=8.5, ncol=len(present), loc="upper center", bbox_to_anchor=(0.5, -0.2))

    ax2 = fig.add_axes((0.75, 0.22, 0.22, 0.54))
    distinct = duplicate_total - duplicate_groups
    ax2.bar([0, 1], [distinct, duplicate_groups], color=[TRAIN_COLOR, TRUE_COLOR], width=0.6)
    ax2.set_xticks([0, 1], ["distinct", "exact copies\nof LLG"])
    for x, v in zip((0, 1), (distinct, duplicate_groups)):
        ax2.text(x, v, f"{v:,}", ha="center", va="bottom", fontsize=9.5)
    ax2.set_ylim(0, duplicate_total * 1.12)
    ax2.set_ylabel("scenarios")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.text(0.75, 0.88, duplicate_label, fontsize=11.5, fontweight="bold")
    return fig


# ---------------------------------------------------------------------------
# F14: literature map
# ---------------------------------------------------------------------------


def _round_box(x: float, y: float, w: float, h: float, color: str, edge: str | None = None) -> FancyBboxPatch:
    return FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.015",
                          facecolor=color, edgecolor=edge or color, linewidth=1.4)


def plot_literature_map(topics: Sequence[Mapping[str, object]]) -> Figure:
    """F14: related-work map. One column per topic, papers as boxes, P4REST on the right.

    Each topic is ``{"name": str, "role": str, "papers": [{"label": str, "year": int | None}]}``.
    """

    n = len(topics)
    fig = Figure(figsize=(max(12.0, 2.7 * n + 0.6), 8.2))
    _style(fig)
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.93))
    ax.set_xlim(0, n + 0.1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    palette = ["#0072B2", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#D55E00"]
    for k, topic in enumerate(topics):
        x0 = k + 0.05
        color = palette[k % len(palette)]
        ax.add_patch(_round_box(x0, 0.86, 0.92, 0.11, color))
        ax.text(x0 + 0.46, 0.915, _wrap(str(topic["name"]), 20), ha="center", va="center", color="white",
                fontsize=9.5, fontweight="bold")
        ax.text(x0 + 0.46, 0.84, _wrap(str(topic.get("role", "")), 28), ha="center", va="top", fontsize=8,
                color="#333333", style="italic")
        lowest = 0.74
        for j, paper in enumerate(topic["papers"]):  # type: ignore[arg-type]
            y = 0.68 - j * 0.092
            lowest = y - 0.037
            ax.add_patch(_round_box(x0, y - 0.037, 0.92, 0.074, "white", edge=color))
            year = f" ({paper['year']})" if paper.get("year") else ""
            ax.text(x0 + 0.46, y, _wrap(f"{paper['label']}{year}", 26), ha="center", va="center", fontsize=7.6)
        ax.annotate("", xy=(x0 + 0.46, 0.145), xytext=(x0 + 0.46, lowest - 0.008),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.6))
    ax.add_patch(_round_box(0.05, 0.02, n - 0.1, 0.12, "#222222"))
    ax.text(n / 2, 0.08, "P4REST: fault localization on unseen radial feeders. "
                         "Where do node type and hierarchy help, and where do simple baselines already win?",
            ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")
    fig.suptitle("Related-work map: what each strand of literature contributes to P4REST", x=0.01,
                 ha="left", fontsize=13, fontweight="bold", y=0.985)
    return fig


# ---------------------------------------------------------------------------
# F15 to F17: the sweep model (architecture, comparison with T-step GNNs, real feeders as rooted trees)
# ---------------------------------------------------------------------------

SWEEP_COLORS = {"up": "#009E73", "down": "#0072B2", "input": "#E69F00", "read": "#CC79A7"}


def toy_depths() -> np.ndarray:
    """Depth of each toy-feeder node from the source (node 0)."""

    _, edges, _ = toy_feeder()
    return bfs_hops(edges, 0, len(_TOY_POS))


def sweep_progress(step: int, direction: str) -> set[int]:
    """Toy nodes whose result is complete after ``step`` steps of a sweep (1-based).

    Backward: after step s the nodes at depth >= D - s have their whole subtree summarised.
    Forward: after step s the nodes at depth <= s know the path from the source.
    """

    depth = toy_depths()
    deepest = int(depth.max())
    if direction == "up":
        return {int(n) for n in np.flatnonzero(depth >= deepest - step)}
    return {int(n) for n in np.flatnonzero(depth <= step)}


def plot_sweep_vs_synchronous(max_steps: int = 5) -> Figure:
    """F16: same toy feeder, three rows. A T-step GNN reaches only T hops; the sweeps cover the tree.

    Row 1: nodes that can have influenced the circled node after t synchronous steps.
    Row 2: backward sweep, nodes whose subtree is fully summarised after step s.
    Row 3: forward sweep, nodes that know the path from the source after step s.
    """

    pos, edges, _ = toy_feeder()
    n_nodes = len(pos)
    target = 9
    hops = bfs_hops(edges, target, n_nodes)
    n_panels = max_steps + 1
    fig = Figure(figsize=(2.55 * n_panels, 9.6))
    _style(fig)
    axes = fig.subplots(3, n_panels)
    base = "#DDDDDD"
    rows = (
        ("T-step GNN (GGNN): what can have reached the circled node", "#E69F00"),
        ("Sweep 1, backward: subtree summaries complete, leaves → root", SWEEP_COLORS["up"]),
        ("Sweep 2, forward: path context known, root → leaves", SWEEP_COLORS["down"]),
    )
    for r, (title, color) in enumerate(rows):
        for step in range(n_panels):
            ax = axes[r][step]
            if r == 0:
                done = {n for n in range(n_nodes) if 0 <= hops[n] <= step}
                ring = {target: PRED_COLOR}
                label = f"{len(done)} of {n_nodes} nodes"
                sub = f"after {step} step{'s' if step != 1 else ''}"
            else:
                direction = "up" if r == 1 else "down"
                done = sweep_progress(step, direction) if step > 0 else (
                    {int(n) for n in np.flatnonzero(toy_depths() >= int(toy_depths().max()))} if direction == "up" else {0}
                )
                ring = {0: "#222222"}
                label = f"{len(done)} of {n_nodes} nodes"
                sub = f"after {step} step{'s' if step != 1 else ''}"
            colors = {n: (color if n in done else base) for n in range(n_nodes)}
            _draw_graph(ax, pos, edges, colors, node_size=130, labels=False, ring=ring,
                        xlim=(-0.4, 5.6), ylim=(-1.6, 1.3))
            ax.set_title(sub, fontsize=9.5)
            ax.text(0.5, -0.02, label, transform=ax.transAxes, ha="center", va="top", fontsize=9)
        axes[r][0].text(-0.05, 1.28, title, transform=axes[r][0].transAxes, fontsize=11, fontweight="bold", color=color)
    fig.suptitle("A T-step GNN sees T hops; two sweeps cover the whole tree whatever its depth", x=0.01,
                 ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.005, "Circle on row 1: the node being scored. Dark ring on rows 2 and 3: the substation (root). "
                          "Toy 12-node feeder, depth 5; on a real feeder with depth 170 the gap is far larger.",
             fontsize=9, color="#444444")
    fig.subplots_adjust(top=0.86, bottom=0.05, left=0.01, right=0.99, hspace=0.45, wspace=0.04)
    return fig


def tree_layout(parent: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """x = depth, y = leaf slots in DFS order with parents centred over their children. Iterative."""

    n = len(parent)
    children: list[list[int]] = [[] for _ in range(n)]
    root = int(np.flatnonzero(parent < 0)[0])
    for v in range(n):
        if parent[v] >= 0:
            children[int(parent[v])].append(v)
    y = np.zeros(n, dtype=float)
    next_slot = 0.0
    stack: list[tuple[int, bool]] = [(root, False)]
    while stack:
        node, visited = stack.pop()
        if visited:
            y[node] = float(np.mean([y[c] for c in children[node]]))
            continue
        if not children[node]:
            y[node] = next_slot
            next_slot += 1.0
            continue
        stack.append((node, True))
        for child in reversed(children[node]):
            stack.append((child, False))
    return np.stack([depth.astype(float), y], axis=1)


def plot_rooted_feeders(feeders: Sequence[Mapping[str, object]]) -> Figure:
    """F17: feeders drawn as rooted trees. Each item: name, parent, depth, types, role (train or test)."""

    n = len(feeders)
    fig = Figure(figsize=(7.5 * n, 6.4))
    _style(fig)
    axes = np.atleast_1d(fig.subplots(1, n))
    for ax, item in zip(axes, feeders):
        parent = np.asarray(item["parent"])
        depth = np.asarray(item["depth"])
        types = np.asarray(item["types"]).astype(int)
        xy = tree_layout(parent, depth)
        size = 36 if len(parent) < 300 else (7 if len(parent) < 3000 else 3)
        width = 0.9 if len(parent) < 300 else 0.35
        for v in range(len(parent)):
            if parent[v] >= 0:
                p = int(parent[v])
                ax.plot([xy[p, 0], xy[v, 0]], [xy[p, 1], xy[v, 1]], color="#9a9a9a", lw=width, zorder=1)
        colors = [_type_color(t) for t in types]
        ax.scatter(xy[:, 0], xy[:, 1], s=size, c=colors, zorder=2, linewidths=0)
        root = int(np.flatnonzero(parent < 0)[0])
        ax.scatter([xy[root, 0]], [xy[root, 1]], s=size * 6 + 30, facecolors="none", edgecolors="#222222", linewidths=1.8, zorder=3)
        ax.annotate("substation (root)", xy=(xy[root, 0], xy[root, 1]), xytext=(depth.max() * 0.08, xy[:, 1].max() * 1.02),
                    fontsize=9, arrowprops=dict(arrowstyle="->", color="#222222"))
        ax.set_xlabel("depth: hops from the substation")
        ax.set_yticks([])
        ax.set_title(f"{item['name']} ({item['role']}): {len(parent):,} nodes, depth {int(depth.max())}",
                     loc="left", fontsize=11, fontweight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
    present = sorted({int(t) for item in feeders for t in np.asarray(item["types"]).astype(int)})
    fig.legend(handles=[Patch(color=_type_color(t), label=_type_name(t)) for t in present], loc="lower center",
               ncol=len(present), frameon=False, fontsize=9)
    fig.suptitle("The two held-out feeders as rooted trees: this is the shape the sweeps follow", x=0.01,
                 ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.88, bottom=0.14, left=0.02, right=0.99, wspace=0.08)
    return fig


# ---------------------------------------------------------------------------
# F18 to F21: evidence from trained models
# ---------------------------------------------------------------------------

DIAG_COLORS = {"GGNN (B1)": "#E69F00", "SweepGnn": "#0072B2", "SweepGnn, 40 epochs": "#56B4E9", "SweepGnn v2 (direct)": "#009E73"}


def _diag_color(label: str, index: int) -> str:
    return DIAG_COLORS.get(label, ["#009E73", "#CC79A7", "#56B4E9", "#D55E00"][index % 4])


def plot_sensitivity_profile(panels: Mapping[str, Mapping[str, Sequence[pd.DataFrame]]], floor: float = 1e-8) -> Figure:
    """F19: share of influence per node by hop distance from the true node, log scale.

    ``panels[title][model]`` is a list with one frame per seed (columns hop, mean_share_per_node).
    """

    fig = Figure(figsize=(6.6 * len(panels), 5.2))
    _style(fig)
    axes = np.atleast_1d(fig.subplots(1, len(panels), sharey=True))
    for ax, (title, models) in zip(axes, panels.items()):
        for i, (label, frames) in enumerate(models.items()):
            color = _diag_color(label, i)
            hops = sorted({int(h) for f in frames for h in f["hop"]})
            matrix = np.full((len(frames), len(hops)), np.nan)
            for r, f in enumerate(frames):
                lookup = dict(zip(f["hop"].astype(int), f["mean_share_per_node"]))
                matrix[r] = [lookup.get(h, np.nan) for h in hops]
            matrix = np.where(matrix <= 0, floor, matrix)
            mean = np.nanmean(matrix, axis=0)
            ax.plot(hops, mean, color=color, lw=2.4, label=f"{label} (mean of {len(frames)} seeds)")
            ax.fill_between(hops, np.nanmin(matrix, axis=0), np.nanmax(matrix, axis=0), color=color, alpha=0.2, lw=0)
        ax.set_yscale("log")
        ax.set_xlabel("hops between the input node and the true fault node")
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.grid(alpha=0.25, which="both")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("share of influence carried by one node\n(log scale; 1e-8 means none)")
    fig.suptitle("Does a far-away measurement still reach the score of the true node?", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.08, right=0.99, wspace=0.08)
    return fig


def plot_accuracy_by_group(
    panels: Mapping[str, Mapping[str, pd.DataFrame]],
    *,
    xlabel: str,
    title: str,
    tick_labels: Mapping[Any, str] | None = None,
) -> Figure:
    """F20: Top-1 (top row) and mean hop error (bottom row) per group, per model.

    ``panels[title][model]`` is a frame with columns group, top1, hop_error, n.
    """

    fig = Figure(figsize=(7.2 * len(panels), 7.6))
    _style(fig)
    axes = fig.subplots(2, len(panels), squeeze=False)
    for c, (ptitle, models) in enumerate(panels.items()):
        groups = list(dict.fromkeys(g for f in models.values() for g in f["group"]))
        width = 0.8 / max(len(models), 1)
        for i, (label, frame) in enumerate(models.items()):
            color = _diag_color(label, i)
            lookup = frame.set_index("group")
            x = np.arange(len(groups)) + (i - (len(models) - 1) / 2) * width
            for r, column in enumerate(("top1", "hop_error")):
                values = [float(lookup.loc[g, column]) if g in lookup.index else np.nan for g in groups]
                axes[r][c].bar(x, values, width=width * 0.92, color=color, alpha=0.85, label=label)
        counts = [int(next((f.set_index("group").loc[g, "n"] for f in models.values() if g in set(f["group"])), 0)) for g in groups]
        labels = [f"{tick_labels.get(g, g) if tick_labels else g}\n(n={n})" for g, n in zip(groups, counts)]
        for r, ylabel in enumerate(("Top-1 (higher is better)", "mean hop error (lower is better)")):
            ax = axes[r][c]
            ax.set_xticks(np.arange(len(groups)), labels, fontsize=8)
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0][c].set_title(ptitle, fontsize=11, loc="left", fontweight="bold")
        axes[1][c].set_xlabel(xlabel)
        axes[0][c].legend(frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.9, bottom=0.1, left=0.07, right=0.99, hspace=0.38, wspace=0.18)
    return fig


def plot_type_embeddings(embedding: np.ndarray, table: pd.DataFrame, present: Sequence[int]) -> Figure:
    """F18: learned equipment-type embeddings (2-D projection) and how type-specific each message rule became."""

    present = [int(t) for t in present]
    centred = embedding[present] - embedding[present].mean(axis=0)
    _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
    xy = centred @ vt[:2].T
    fig = Figure(figsize=(13.5, 5.4))
    _style(fig)
    ax_e, ax_c = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.25]})
    for t, (px, py) in zip(present, xy):
        ax_e.scatter([px], [py], s=170, color=_type_color(t), edgecolors="white", linewidths=1.2, zorder=3)
        ax_e.annotate(_type_name(t), (px, py), textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax_e.set_title("Learned embedding of each equipment type\n(2-D projection; closer = treated more alike)", loc="left",
                   fontsize=11, fontweight="bold")
    ax_e.set_xlabel("first principal direction")
    ax_e.set_ylabel("second principal direction")
    ax_e.grid(alpha=0.25)
    ax_e.spines[["top", "right"]].set_visible(False)
    width = 0.38
    for k, (direction, color) in enumerate((("up", SWEEP_COLORS["up"]), ("down", SWEEP_COLORS["down"]))):
        sub = table[table["direction"] == direction].set_index("type")
        values = [float(sub.loc[t, "ratio"]) for t in present]
        ax_c.bar(np.arange(len(present)) + (k - 0.5) * width, values, width=width * 0.95, color=color,
                 label=f"{direction} sweep message")
    ax_c.set_xticks(np.arange(len(present)), [_type_name(t) for t in present], rotation=30, ha="right", fontsize=9)
    ax_c.set_ylabel("size of the type-specific correction\nrelative to the shared message rule")
    ax_c.set_title("How type-specific each message rule became", loc="left", fontsize=11, fontweight="bold")
    ax_c.legend(frameon=False, fontsize=9)
    ax_c.grid(axis="y", alpha=0.25)
    ax_c.spines[["top", "right"]].set_visible(False)
    fig.suptitle("What the model learned about equipment types", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.82, bottom=0.2, left=0.06, right=0.99, wspace=0.28)
    return fig


def plot_scenario_pair(
    parent: np.ndarray,
    depth: np.ndarray,
    types: np.ndarray,
    scenarios: Sequence[Mapping[str, object]],
    feeder: str,
) -> Figure:
    """F21: the same fault on the rooted tree, with each model's answer.

    Each scenario: {"true": node, "preds": {model label: node}, "note": text}.
    """

    xy = tree_layout(parent, depth)
    fig = Figure(figsize=(8.6 * len(scenarios), 7.4))
    _style(fig)
    axes = np.atleast_1d(fig.subplots(1, len(scenarios)))
    markers = {"GGNN (B1)": ("s", "#E69F00"), "SweepGnn": ("^", "#0072B2"), "SweepGnn, 40 epochs": ("v", "#56B4E9"),
               "SweepGnn v2 (direct)": ("D", "#009E73")}
    for ax, scenario in zip(axes, scenarios):
        for v in range(len(parent)):
            if parent[v] >= 0:
                p = int(parent[v])
                ax.plot([xy[p, 0], xy[v, 0]], [xy[p, 1], xy[v, 1]], color="#b0b0b0", lw=0.8, zorder=1)
        ax.scatter(xy[:, 0], xy[:, 1], s=34, c=[_type_color(int(t)) for t in types], zorder=2, linewidths=0)
        true = int(scenario["true"])
        ax.scatter([xy[true, 0]], [xy[true, 1]], s=520, facecolors="none", edgecolors=TRUE_COLOR, linewidths=3, zorder=4)
        for k, (label, node) in enumerate(dict(scenario["preds"]).items()):  # type: ignore[arg-type]
            marker, color = markers.get(label, ("o", "#333333"))
            node = int(node)
            dx = (k - 0.5) * 0.18
            ax.scatter([xy[node, 0] + dx], [xy[node, 1]], s=170, marker=marker, color=color, edgecolors="black",
                       linewidths=1.2, zorder=5, label=f"{label} answer (node {node})")
        ax.scatter([], [], s=200, facecolors="none", edgecolors=TRUE_COLOR, linewidths=3, label=f"true fault (node {true})")
        ax.set_xlabel("depth: hops from the substation")
        ax.set_yticks([])
        ax.set_title(str(scenario.get("note", "")), fontsize=10.5, loc="left", fontweight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
    fig.suptitle(f"The same fault on {feeder}, as each model sees it", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.86, bottom=0.28, left=0.02, right=0.99, wspace=0.1)
    return fig


# ---------------------------------------------------------------------------
# F22 to F27: failure analysis
# ---------------------------------------------------------------------------

_FALLBACK_COLORS = ["#E69F00", "#0072B2", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]


def _label_color(label: str, index: int) -> str:
    return DIAG_COLORS.get(label, _FALLBACK_COLORS[index % len(_FALLBACK_COLORS)])


def plot_training_curves(
    curves: Mapping[str, Sequence[pd.DataFrame]], test_top1: Mapping[str, Sequence[float]], seeds: Sequence[int]
) -> Figure:
    """F22: train loss, validation loss per epoch, and the final held-out Top-1, per training variant.

    ``curves[label]`` has one frame per seed (epoch, train_loss, val_loss); ``test_top1[label]`` one value per seed.
    """

    fig = Figure(figsize=(16.5, 5.2))
    _style(fig)
    ax_train, ax_val, ax_top = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for i, (label, frames) in enumerate(curves.items()):
        color = _label_color(label, i)
        for s, frame in enumerate(frames):
            style = ["-", "--", ":"][s % 3]
            ax_train.plot(frame["epoch"], frame["train_loss"], style, color=color, lw=1.6, label=label if s == 0 else None)
            ax_val.plot(frame["epoch"], frame["val_loss"], style, color=color, lw=1.6, label=label if s == 0 else None)
            best = int(frame["val_loss"].to_numpy().argmin())
            ax_val.scatter([frame["epoch"].iloc[best]], [frame["val_loss"].iloc[best]], s=36, color=color, zorder=3)
    for ax, title in ((ax_train, "Training loss"), (ax_val, "Validation loss (dot = epoch kept)")):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy over nodes")
        ax.set_ylim(0.5, 2.2)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    ax_val.legend(frameon=False, fontsize=9, title="line style = seed, in order " + ", ".join(str(s) for s in seeds), title_fontsize=8)
    width = 0.8 / max(len(test_top1), 1)
    for i, (label, values) in enumerate(test_top1.items()):
        x = np.arange(len(values)) + (i - (len(test_top1) - 1) / 2) * width
        ax_top.bar(x, values, width=width * 0.92, color=_label_color(label, i), alpha=0.85, label=label)
    ax_top.set_xticks(np.arange(len(seeds)), [f"seed {s}" for s in seeds])
    ax_top.set_title("Held-out Top-1 of the kept model", loc="left", fontsize=11, fontweight="bold")
    ax_top.set_ylabel("Top-1 on the unseen feeder")
    ax_top.set_ylim(0, 0.7)
    ax_top.grid(axis="y", alpha=0.25)
    ax_top.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Does training longer or changing the design help?", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.05, right=0.99, wspace=0.28)
    return fig


def plot_val_vs_test(left: pd.DataFrame, right: pd.DataFrame) -> Figure:
    """F23: does what the validation split measures predict how the model does on the unseen feeder?

    ``left``: columns label, seed, x (validation Top-1), y (held-out Top-1). ``right``: label, seed, x (best validation loss), y.
    """

    fig = Figure(figsize=(12.5, 5.2))
    _style(fig)
    ax_l, ax_r = fig.subplots(1, 2)
    for ax, frame, xlabel, title in (
        (ax_l, left, "Top-1 on validation scenarios (feeders seen in training)", "Validation Top-1 against held-out Top-1"),
        (ax_r, right, "best validation loss (lower is better)", "Validation loss against held-out Top-1"),
    ):
        for i, (label, group) in enumerate(frame.groupby("label", sort=False)):
            ax.scatter(group["x"], group["y"], s=70, color=_label_color(label, i), edgecolors="white", zorder=3, label=label)
            for _, row in group.iterrows():
                ax.annotate(f"seed {int(row['seed'])}", (row["x"], row["y"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Top-1 on the unseen feeder")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    lim = [0, 1]
    ax_l.plot(lim, lim, color="#999999", lw=1, ls="--")
    ax_l.set_xlim(0, 1)
    ax_l.set_ylim(0, 1)
    ax_l.text(0.02, 0.97, "dashed: validation = held-out", transform=ax_l.transAxes, fontsize=8, va="top", color="#666666")
    fig.suptitle("Can the validation split pick the model that generalises?", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.06, right=0.99, wspace=0.22)
    return fig


def plot_type_confusion(matrices: Mapping[str, pd.DataFrame], counts: Mapping[str, pd.Series]) -> Figure:
    """F24: for faults on each equipment type (rows), what type of equipment does the model name (columns).

    ``matrices[title]`` is the row-normalised confusion; ``counts[title]`` the number of true scenarios per type.
    """

    n = len(matrices)
    fig = Figure(figsize=(6.4 * n + 1.2, 6.2))
    _style(fig)
    axes = np.atleast_1d(fig.subplots(1, n))
    image = None
    for ax, (title, matrix) in zip(axes, matrices.items()):
        image = ax.imshow(matrix.to_numpy(dtype=float), vmin=0, vmax=1, cmap="Blues")
        names = [NODE_TYPE_NAMES.get(int(t), str(t)) for t in matrix.columns]
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
        ylabels = [f"{NODE_TYPE_NAMES.get(int(t), str(t))} (n={int(counts[title].get(t, 0))})" for t in matrix.index]
        ax.set_yticks(range(len(ylabels)), ylabels, fontsize=8)
        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                value = matrix.iloc[r, c]
                if np.isfinite(value) and value >= 0.05:
                    ax.text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=7.5, color="white" if value > 0.55 else "black")
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("equipment type of the predicted node")
    axes[0].set_ylabel("equipment type of the true fault node")
    cax = fig.add_axes([0.905, 0.3, 0.014, 0.5])
    fig.colorbar(image, cax=cax, label="share of faults of that type")
    fig.suptitle("When the model is wrong, what kind of equipment does it name?", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.25, left=0.1, right=0.88, wspace=0.55)
    return fig


def plot_hop_cdf(panels: Mapping[str, Mapping[str, Sequence[pd.DataFrame]]]) -> Figure:
    """F25: share of faults answered within h hops of the true node. ``panels[title][model]`` = frames per seed (hop, share)."""

    fig = Figure(figsize=(6.4 * len(panels), 5.2))
    _style(fig)
    axes = np.atleast_1d(fig.subplots(1, len(panels)))
    for ax, (title, models) in zip(axes, panels.items()):
        for i, (label, frames) in enumerate(models.items()):
            color = _label_color(label, i)
            stack = np.stack([f["share"].to_numpy() for f in frames])
            hop = frames[0]["hop"].to_numpy()
            ax.plot(hop, stack.mean(axis=0), color=color, lw=2.2, label=f"{label} (mean of {len(frames)} seeds)")
            ax.fill_between(hop, stack.min(axis=0), stack.max(axis=0), color=color, alpha=0.18, lw=0)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("hops between the model's answer and the true node")
        ax.set_ylim(0, 1.02)
        ax.set_xticks(range(0, 21, 2))
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    axes[0].set_ylabel("share of faults answered within that many hops")
    fig.suptitle("Right neighbourhood, wrong node? How close the answers are", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.07, right=0.99, wspace=0.14)
    return fig


def plot_paired_correctness(table: pd.DataFrame, label_a: str, label_b: str) -> Figure:
    """F26: per seed, how many scenarios each model gets right alone, both, or neither (shares of all scenarios).

    ``table`` columns: panel, seed, both, only_a, only_b, neither, n, oracle_top1.
    """

    panels = list(dict.fromkeys(table["panel"]))
    fig = Figure(figsize=(6.4 * len(panels), 5.4))
    _style(fig)
    axes = np.atleast_1d(fig.subplots(1, len(panels)))
    parts = (("both", "both right", "#009E73"), ("only_a", f"only {label_a}", _label_color(label_a, 0)),
             ("only_b", f"only {label_b}", _label_color(label_b, 1)), ("neither", "neither", "#CCCCCC"))
    for ax, panel in zip(axes, panels):
        sub = table[table["panel"] == panel].reset_index(drop=True)
        bottom = np.zeros(len(sub))
        for column, name, color in parts:
            share = (sub[column] / sub["n"]).to_numpy()
            ax.bar(range(len(sub)), share, bottom=bottom, color=color, label=name, width=0.62)
            for r, (s, b) in enumerate(zip(share, bottom)):
                if s >= 0.06:
                    ax.text(r, b + s / 2, f"{s:.2f}", ha="center", va="center", fontsize=8.5)
            bottom += share
        for r, value in enumerate(sub["oracle_top1"]):
            ax.hlines(value, r - 0.36, r + 0.36, color="black", lw=1.6)
        ax.set_xticks(range(len(sub)), [f"seed {int(s)}" for s in sub["seed"]])
        ax.set_ylim(0, 1)
        ax.set_title(panel, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("share of held-out scenarios")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="black", lw=1.6))
    labels.append("oracle: right if either is right")
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Do the two models fail on the same faults?", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.2, left=0.07, right=0.99, wspace=0.14)
    return fig


def plot_signal_contrast(table: pd.DataFrame, train_feeders: Sequence[str], test_feeders: Sequence[str]) -> Figure:
    """F27: how large the fault-minus-prefault change is at the true node and at increasing distance, per feeder.

    ``table`` columns: feeder, true, hop1, hop2to4, hop5plus (mean absolute change in normalised inputs).
    """

    feeders = [f for f in ordered_feeders(table["feeder"]) if f in set(table["feeder"])]
    fig = Figure(figsize=(14.5, 5.6))
    _style(fig)
    ax_a, ax_b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    names = [("true", "true node", "#D55E00"), ("hop1", "1 hop away", "#E69F00"), ("hop2to4", "2 to 4 hops", "#56B4E9"),
             ("hop5plus", "5+ hops", "#999999")]
    lookup = table.set_index("feeder")
    width = 0.8 / len(names)
    for i, (column, name, color) in enumerate(names):
        x = np.arange(len(feeders)) + (i - (len(names) - 1) / 2) * width
        ax_a.bar(x, [float(lookup.loc[f, column]) for f in feeders], width=width * 0.92, color=color, label=name)
    tick = [f"{f}\n({'unseen' if f in set(test_feeders) else 'train'})" for f in feeders]
    ax_a.set_xticks(np.arange(len(feeders)), tick, fontsize=9)
    ax_a.set_ylabel("mean |fault - prefault| of the inputs")
    ax_a.set_title("How much the inputs change, by distance from the fault", loc="left", fontsize=11, fontweight="bold")
    ax_a.legend(frameon=False, fontsize=9)
    ratio = [float(lookup.loc[f, "true"] / lookup.loc[f, "hop5plus"]) if lookup.loc[f, "hop5plus"] > 0 else np.nan for f in feeders]
    colors = ["#D55E00" if f in set(test_feeders) else "#4C78A8" for f in feeders]
    ax_b.bar(range(len(feeders)), ratio, color=colors)
    ax_b.axhline(1.0, color="#666666", lw=1, ls="--")
    ax_b.set_xticks(range(len(feeders)), feeders, rotation=30, ha="right", fontsize=9)
    ax_b.set_ylabel("true-node change / far-node change")
    ax_b.set_title("Contrast (1 = fault invisible)", loc="left", fontsize=11, fontweight="bold")
    for ax in (ax_a, ax_b):
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Is the fault visible in the inputs, and is it the same on unseen feeders?", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.2, left=0.07, right=0.99, wspace=0.18)
    return fig
