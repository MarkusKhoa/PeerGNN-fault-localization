"""Tables and publication figure for the inference study."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def write_latency_report(out: Path, timings: list[dict], profiles: list[dict]) -> None:
    raw = pd.DataFrame(timings)
    keys = ["feeder", "n_nodes", "n_edges", "model", "training_seed", "graph_layers"]
    summary = raw.groupby(keys, sort=False)["latency_ms"].agg(
        p50_ms="median", p95_ms=lambda values: values.quantile(0.95),
    ).reset_index()
    paper = summary.groupby(["model", "feeder"], sort=False)[["p50_ms", "p95_ms"]].median()
    feeders = list(raw["feeder"].unique())
    headers = ["Model", *(f"{feeder} ({raw.loc[raw.feeder == feeder, 'n_nodes'].iloc[0]:,} nodes)" for feeder in feeders)]
    lines = [
        "# CPU inference latency",
        "",
        "Single-thread FP32, batch size 1. Each cell is p50 / p95 in ms per scenario. "
        "Percentiles are computed per checkpoint and then summarized by their median across checkpoints. "
        "Timing starts with the released input tensor and topology in memory and includes feature construction "
        "and selection of the five highest-scoring nodes.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---", *["---:" for _ in feeders]]) + " |",
    ]
    for name in raw["model"].unique():
        cells = [f"{paper.loc[(name, feeder), 'p50_ms']:.3f} / {paper.loc[(name, feeder), 'p95_ms']:.3f}" for feeder in feeders]
        lines.append("| " + " | ".join([name, *cells]) + " |")
    lines.extend([
        "",
        "The appendix CSV reports parameters and FLOPs counted by the CPU PyTorch profiler at training seed 42. "
        "The counted operators are listed per measurement. Sorting, rank lookup, and scatter operations "
        "contribute to latency and fall outside the profiler's FLOP count.",
    ])
    raw.to_csv(out / "latency_samples.csv", index=False)
    summary.to_csv(out / "latency_by_checkpoint.csv", index=False)
    pd.DataFrame(profiles).to_csv(out / "profiled_flops.csv", index=False)
    (out / "latency_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_noise_report(out: Path, scores: pd.DataFrame, *, smoke: bool) -> None:
    metrics = ["top1", "top1_drop_pp", "bbe_hops"]
    keys = ["feeder", "model", "condition"]
    per_checkpoint = scores.groupby([*keys, "training_seed"], sort=False)[metrics].mean()
    summary = per_checkpoint.groupby(keys, sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out / "noise_summary.csv", index=False)
    lines = [
        "# Sensitivity to simulated measurement noise",
        "",
        "SNR is defined per electrical channel in the released, normalized feature space. Values are "
        "mean ± sample SD across training seeds after averaging the noise draws for each checkpoint. "
        "The Top-1 drop is clean accuracy minus noisy accuracy on the same scenarios.",
        "",
        "| Feeder | Model | SNR (dB) | Top-1 (%) | Top-1 drop (pp) | BBE (hops) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        cells = []
        for metric, scale in zip(metrics, (100.0, 1.0, 1.0)):
            mean = getattr(row, f"{metric}_mean") * scale
            std = getattr(row, f"{metric}_std") * scale
            cells.append(f"{mean:.2f}" if smoke else f"{mean:.2f} ± {std:.2f}")
        lines.append("| " + " | ".join([row.feeder, row.model, row.condition, *cells]) + " |")
    (out / "noise_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _plot_noise(out, summary, smoke=smoke)


def write_factorial_effects(out: Path, scores: pd.DataFrame, variants: tuple[str, ...]) -> None:
    """Paired differences on each training seed, after averaging its matched noise draws."""
    hard_clean, hard_noise, deadband_clean, deadband_noise = variants
    keys = ["feeder", "condition", "training_seed"]
    metrics = ["top1", "bbe_hops"]
    paired = scores.groupby([*keys, "noise_seed"], dropna=False)["model"].agg(lambda values: set(values))
    if not all(models == set(variants) for models in paired):
        raise ValueError("Missing variants in at least one paired noise condition")
    table = scores.groupby([*keys, "model"])[metrics].mean().unstack("model")

    rows = []
    for before, after, name in (
        (hard_clean, hard_noise, "Augmentation with hard rank"),
        (deadband_clean, deadband_noise, "Augmentation with deadband"),
        (hard_clean, deadband_clean, "Deadband with clean training"),
        (hard_noise, deadband_noise, "Deadband with augmented training"),
        (hard_clean, deadband_noise, "Combined vs hard rank clean training"),
    ):
        rows.append(table.xs(after, axis=1, level="model").subtract(table.xs(before, axis=1, level="model")).assign(effect=name))
    interaction = rows[1][metrics] - rows[0][metrics]
    rows.append(interaction.assign(effect="Augmentation by deadband interaction"))
    effects = pd.concat(rows).reset_index().rename(columns={"top1": "top1_delta_pp", "bbe_hops": "bbe_delta_hops"})
    effects["top1_delta_pp"] *= 100
    effects.to_csv(out / "paired_effects_by_checkpoint.csv", index=False)
    summary = effects.groupby(["feeder", "condition", "effect"], sort=False)[["top1_delta_pp", "bbe_delta_hops"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(out / "paired_effects.csv", index=False)


def _plot_noise(out: Path, summary: pd.DataFrame, *, smoke: bool) -> None:
    from matplotlib.figure import Figure

    colors = ("#0072B2", "#E69F00", "#606060", "#009E73", "#CC79A7")
    markers = ("o", "s", "^", "D", "v")
    line_styles = ("-", "--", ":", "-.", (0, (5, 2, 1, 2, 1, 2)))
    conditions = ("30", "clean") if smoke else ("20", "30", "40", "clean")
    names = {"DISCOp21": "DISCO p21", "EPRIckt24": "EPRI ckt24"}
    fig = Figure(figsize=(7.1, 3.2), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for letter, (feeder, rows), ax in zip("AB", summary.groupby("feeder", sort=False), axes):
        for (model, values), color, marker, line in zip(rows.groupby("model", sort=False), colors, markers, line_styles):
            points = values.set_index("condition").loc[list(conditions)]
            ax.errorbar(
                np.arange(len(conditions)), points["top1_mean"] * 100.0,
                yerr=None if smoke else points["top1_std"] * 100.0, color=color,
                marker=marker, linestyle=line, markersize=4, linewidth=1.25, capsize=2, label=model,
            )
        ax.set_title(f"{letter}  {names[feeder]}", loc="left", fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(conditions)), [*conditions[:-1], "Clean"])
        ax.set_xlabel("Normalized-feature SNR (dB)", fontsize=9)
        ax.set_ylim(0, 100)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Top-1 accuracy (%)", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.savefig(out / "noise_robustness.pdf")
    fig.savefig(out / "noise_robustness.png", dpi=300)
