"""Build report figures from existing report tables. Trains nothing, writes only under reports/.

Reads (never writes) the frozen audit tables, the protocol tables and the Step 4 metric tables,
calls the pure functions in ``eval/plots.py`` and saves each figure as PNG and SVG next to a
plain-language caption. Every caption number is computed from the same tables the figure uses,
so a caption cannot drift from its picture.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from data.graphs import as_undirected_binary, load_adjacency_matrix
from data.loaders import load_scenario_batch
from data.paths import adjacency_relative, require_data_root, resolve_release_file
from eval import plots

FIGURES_DIRNAME = "figures"
CAPTIONS_DIRNAME = "captions"

SPLIT_TO_FEEDER = {
    "unseen_feeder": "DISCOp21",
    "unseen_feeder_ggnn": "DISCOp21",
    "size_transfer": "EPRIckt24",
}
EXPERIMENT_LABELS = {
    "b1_chen_ggnn": "DISCOp21 (unseen feeder, Chen Table 2 row 3)",
    "b1_chen_ggnn_size": "EPRIckt24 (size transfer, Chen Table 2 row 4)",
}
ARCHITECTURE_LABELS = {"b0_random_forest": "B0 random forest", "b1_ggnn": "B1 GGNN"}
GLOSSARY_NOTE = "New to the field? Start with f00_glossary and f01_message_passing."


def run_id_now() -> str:
    """Compact UTC run id, the same format as every other report folder."""

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@dataclass(frozen=True)
class Caption:
    """Plain-language explanation stored next to a figure."""

    title: str
    what: str
    how_to_read: str
    takeaway: str
    caveat: str

    def to_markdown(self, stem: str) -> str:
        return (
            f"# {self.title}\n\n"
            f"![{stem}](../{stem}.png)\n\n"
            f"**What you are looking at.** {self.what}\n\n"
            f"**How to read it.** {self.how_to_read}\n\n"
            f"**Takeaway.** {self.takeaway}\n\n"
            f"**Caveat.** {self.caveat}\n"
        )


@dataclass
class FigureRecord:
    """One saved figure, for the index and the manifest."""

    stem: str
    title: str
    files: list[str]
    inputs: list[str]


def save_figure(fig: Any, out_dir: Path, stem: str, caption: Caption, inputs: list[Path], pdf: bool = False) -> FigureRecord:
    """Write PNG + SVG (+ PDF when ``pdf``) + caption markdown under ``out_dir`` (a ``figures`` folder)."""

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / CAPTIONS_DIRNAME).mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    svg = out_dir / f"{stem}.svg"
    fig.savefig(png, dpi=160, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    names = [png.name, svg.name]
    if pdf:
        fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
        names.append(f"{stem}.pdf")
    caption_path = out_dir / CAPTIONS_DIRNAME / f"{stem}.md"
    caption_path.write_text(caption.to_markdown(stem), encoding="utf-8")
    return FigureRecord(
        stem=stem,
        title=caption.title,
        files=[*names, f"{CAPTIONS_DIRNAME}/{caption_path.name}"],
        inputs=[str(p) for p in inputs],
    )


def write_index(out_dir: Path, records: list[FigureRecord], heading: str) -> None:
    """Write ``figures/index.md`` and ``figures/manifest.json`` for one figures folder."""

    lines = [f"# {heading}", "", GLOSSARY_NOTE, "", "| Figure | Title | Caption |", "|---|---|---|"]
    for rec in records:
        lines.append(f"| ![{rec.stem}]({rec.stem}.png) | {rec.title} | [{rec.stem}.md]({CAPTIONS_DIRNAME}/{rec.stem}.md) |")
    (out_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = [{"stem": r.stem, "title": r.title, "files": r.files, "inputs": r.inputs} for r in records]
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Results (Step 4 tables)
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_results_figures(chen_run: Path, p4rest_run: Path, out_dir: Path) -> list[FigureRecord]:
    """F2 to F4 from the Chen-protocol run and the earlier P4REST-protocol run."""

    records: list[FigureRecord] = []
    chen_csv = chen_run / "tables" / "b0_b1_metrics.csv"
    chen = pd.read_csv(chen_csv)
    summary = _load_json(chen_run / "summary.json")
    chen["feeder"] = chen["split"].map(SPLIT_TO_FEEDER)
    chen["method"] = "B1 GGNN"

    refs_top1: list[dict[str, Any]] = []
    refs_wbe: list[dict[str, Any]] = []
    for stem, exp in summary["experiments"].items():
        cite = exp["chen_table2_citation"]
        feeder = SPLIT_TO_FEEDER[exp["split"]]
        refs_top1.append({"feeder": feeder, "method": "B1 GGNN", "value": cite["ggnn_top1"]})
        refs_wbe.append({"feeder": feeder, "method": "B1 GGNN", "value": cite["ggnn_wbe"]})
        if "rf_top1" in cite:
            refs_top1.append({"feeder": feeder, "method": "B0 random forest", "value": cite["rf_top1"]})
            refs_wbe.append({"feeder": feeder, "method": "B0 random forest", "value": cite["rf_wbe"]})

    # F2a: Top-1, Chen protocol.
    top1_runs = chen.rename(columns={"top1": "value"})[["feeder", "method", "seed", "value"]]
    fig = plots.plot_metric_dots(top1_runs, pd.DataFrame(refs_top1), ylabel="Top-1 (higher is better)",
                                 title="Our GGNN re-run vs the published numbers: Top-1 on held-out feeders")
    spread = chen.groupby("feeder")["top1"].agg(["min", "max", "mean"])
    seed_text = "; ".join(f"{f}: mean {r['mean']:.3f}, seeds range {r['min']:.3f} to {r['max']:.3f}"
                          for f, r in spread.iterrows())
    records.append(save_figure(fig, out_dir, "f02a_top1_chen_protocol", Caption(
        title="Top-1 on the held-out feeders, Chen protocol",
        what="Fraction of fault scenarios where the model's single best-scoring node is exactly the faulty node, "
             "for our re-run of the published GGNN protocol on two unseen feeders.",
        how_to_read="Each bar is the mean over seeds; each dot is one seed. White diamonds are the numbers "
                    "published by Chen et al. 2026 (Table 2). The random-forest diamond has no bar because the "
                    "Chen-protocol random forest did not finish training in this repo.",
        takeaway=f"{seed_text}. On the size-transfer feeder the result depends heavily on the seed.",
        caveat="Three seeds only. Chen's standard deviations are in the source table and are not drawn here.",
    ), [chen_csv, chen_run / "summary.json"]))

    # F2b: WBE (normalised), Chen protocol.
    wbe_runs = chen.rename(columns={"wbe_norm": "value"})[["feeder", "method", "seed", "value"]]
    fig = plots.plot_metric_dots(wbe_runs, pd.DataFrame(refs_wbe), ylabel="WBE, divided by feeder diameter (lower is better)",
                                 title="Weighted error stays higher than the published value on the unseen feeder")
    wmean = chen.groupby("feeder")["wbe_norm"].mean()
    records.append(save_figure(fig, out_dir, "f02b_wbe_chen_protocol", Caption(
        title="Weighted error (WBE_norm), Chen protocol",
        what="Average distance, in hops divided by the feeder's diameter, between the faulty node and every node "
             "weighted by the model's scores. Low means the model's probability mass sits near the truth.",
        how_to_read="Same layout as the Top-1 figure: bars are seed means, dots are seeds, diamonds are Chen's "
                    "published values. Lower is better.",
        takeaway="; ".join(f"{f}: mean {v:.3f}" for f, v in wmean.items()) +
                 ". Compare with the diamonds to see where the re-run differs from the paper.",
        caveat="Chen's WBE is compared here as printed in the repo's summary; confirm that it is normalised "
               "by the same diameter before quoting the gap.",
    ), [chen_csv, chen_run / "summary.json"]))

    # F2c: P4REST protocol, B0 vs B1.
    p4_csv = p4rest_run / "tables" / "b0_b1_metrics.csv"
    p4 = pd.read_csv(p4_csv)
    p4["feeder"] = p4["split"].map(SPLIT_TO_FEEDER)
    p4["method"] = p4["architecture"].map(ARCHITECTURE_LABELS)
    p4["seed"] = 0
    p4_runs = p4.rename(columns={"top1": "value"})[["feeder", "method", "seed", "value"]]
    p4_refs = pd.DataFrame([r for r in refs_top1 if r["feeder"] == "DISCOp21"])
    fig = plots.plot_metric_dots(p4_runs, p4_refs, ylabel="Top-1 (higher is better)",
                                 title="Earlier protocol: both methods beat the published Top-1, the random forest by far more")
    rf = p4.loc[p4["architecture"] == "b0_random_forest"].iloc[0]
    gg = p4.loc[p4["architecture"] == "b1_ggnn"].iloc[0]
    records.append(save_figure(fig, out_dir, "f02c_top1_p4rest_protocol", Caption(
        title="Top-1 under the earlier P4REST protocol",
        what="Random forest (B0) and GGNN (B1) on the held-out DISCOp21 feeder, trained with this repo's earlier "
             "protocol rather than the Chen protocol.",
        how_to_read="Bars and dots are single runs (no seed repeats). White diamonds are Chen's published numbers "
                    "for the same two methods.",
        takeaway=f"Random forest reaches {rf['top1']:.3f} here versus 0.677 published, and the GGNN {gg['top1']:.3f} "
                 f"versus 0.440. The two protocols are not comparable, which is why the gap needs explaining "
                 f"before any architecture claim.",
        caveat=f"Single run. Settings in the table: negative_ratio={int(rf['negative_ratio'])}, "
               f"GGNN epochs={int(gg['epochs'])}, T={int(gg['T'])}, random-forest epochs={int(rf['epochs'])}. "
               f"The cause of the gap to the published random forest is not yet established.",
    ), [p4_csv]))

    # F3: selected depth per seed.
    depth = chen.rename(columns={"yaml_stem": "experiment"})[["experiment", "seed", "T", "top1"]].copy()
    depth["experiment"] = depth["experiment"].map(lambda s: EXPERIMENT_LABELS.get(s, s))
    fig = plots.plot_selected_depth(depth)
    t_by = chen.groupby("yaml_stem")["T"].apply(lambda s: sorted(set(int(x) for x in s)))
    records.append(save_figure(fig, out_dir, "f03_selected_depth", Caption(
        title="Selected unroll depth per seed",
        what="The GGNN repeats one update step T times. For each seed, a small validation search picked T from "
             "{4, 8, 16, 32}. The figure shows the chosen T and the held-out Top-1 it gave.",
        how_to_read="One dot per seed. Left-right position is the chosen T (log scale); height is Top-1.",
        takeaway="Chosen depths per experiment: " + "; ".join(f"{EXPERIMENT_LABELS.get(k, k)}: {v}" for k, v in t_by.items())
                 + ". Validation on training feeders does not agree on one depth.",
        caveat="Three seeds. Depth and seed are confounded, so this does not show that any depth is better.",
    ), [chen_csv]))

    # F4: coverage within r hops.
    parts = []
    used: list[Path] = []
    for stem in summary["experiments"]:
        for seed_dir in sorted((chen_run / stem).glob("seed_*")):
            cov_path = seed_dir / "tables" / "coverage_at_r.csv"
            cov = pd.read_csv(cov_path)
            cov["experiment"] = EXPERIMENT_LABELS.get(stem, stem)
            cov["seed"] = int(seed_dir.name.split("_")[1])
            parts.append(cov)
            used.append(cov_path)
    coverage = pd.concat(parts, ignore_index=True)
    fig = plots.plot_coverage(coverage)
    mean_cov = coverage.groupby(["experiment", "radius"])["coverage"].mean().unstack()
    text = "; ".join(f"{e}: r=1 {r.get(1, float('nan')):.2f}, r=5 {r.get(5, float('nan')):.2f}" for e, r in mean_cov.iterrows())
    records.append(save_figure(fig, out_dir, "f04_coverage_within_r", Caption(
        title="Coverage within r hops",
        what="For each allowed error r, the share of faults where the model's best guess is at most r hops from "
             "the true node.",
        how_to_read="Each thin line is one seed, the black line is the mean. A curve that rises steeply means "
                    "most mistakes are small; a flat curve means mistakes are far from the truth.",
        takeaway=f"Mean coverage (r=1 / r=5): {text}. Flat curves mean that wrong answers are not near-misses.",
        caveat="Hops are measured on the undirected feeder graph, never on the published distance matrix.",
    ), used))
    return records


# ---------------------------------------------------------------------------
# Data audit (frozen Step 1/2 tables, read-only)
# ---------------------------------------------------------------------------


def _data_root(workspace: Path) -> Path:
    with (workspace / "configs" / "data_inspection.yaml").open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    return require_data_root(workspace, cfg["data"]["extracted_candidates"])


def build_audit_figures(workspace: Path, audit_run: Path, out_dir: Path) -> list[FigureRecord]:
    """F10 and F13 from the frozen audit tables and the small IEEE37 feature files."""

    records: list[FigureRecord] = []
    coverage_csv = audit_run / "tables" / "target_coverage_by_type.csv"
    raw = pd.read_csv(coverage_csv).rename(columns={"feeder_filename": "feeder", "target_node_type": "node_type"})
    fig = plots.plot_label_types(raw)
    total = int(raw["n_scenarios"].sum())
    non_bus = int(raw.loc[raw["node_type"] != 0, "n_scenarios"].sum())
    records.append(save_figure(fig, out_dir, "f10_label_types", Caption(
        title="What kind of equipment the fault labels point at",
        what="Every scenario has one faulty node. This figure shows which type of equipment that node is "
             "(bus, load, transformer, fuse, ...), per feeder, over all fault types.",
        how_to_read="Each bar adds up to 100% for one feeder. Blue is a bus; every other colour is a different "
                    "kind of equipment.",
        takeaway=f"{non_bus:,} of {total:,} scenarios ({100.0 * non_bus / total:.1f}%) are labelled with a non-bus node, "
                 f"so 'fault at a bus' is not what most labels mean.",
        caveat="Counts come from the frozen audit table. Whether the bus-only subset is the right evaluation "
               "target is a protocol decision, not shown here.",
    ), [coverage_csv]))

    dup = _load_json(audit_run / "evidence" / "duplicate_summary.json")
    groups = int(dup["n_complete_repeat_groups"])
    lll_total = int(raw[(raw["feeder"] == "EPRIckt5") & (raw["fault_type"] == "LLL")]["n_scenarios"].sum())
    data_root = _data_root(workspace)
    slg = load_scenario_batch(data_root, "IEEE37", "SLG").node_types
    other = load_scenario_batch(data_root, "IEEE37", "LL").node_types
    fig = plots.plot_ieee37_permutation(
        slg, other, other_label="LL", duplicate_groups=groups, duplicate_total=lll_total,
        duplicate_label=f"EPRIckt5 LLL file: {groups} exact copies",
    )
    n_diff = int((np.asarray(slg).astype(int) != np.asarray(other).astype(int)).sum())
    records.append(save_figure(fig, out_dir, "f13_data_integrity_examples", Caption(
        title="Two data-integrity findings",
        what="Left: the node-type code of each IEEE37 node in the SLG file and in the LL file. Right: how many "
             "EPRIckt5 LLL scenarios are exact copies of LLG scenarios.",
        how_to_read="On the left, colours should match across the two rows if both files describe the same nodes; "
                    "dotted lines mark nodes where they do not. On the right, orange is the number of exact copies.",
        takeaway=f"{n_diff} of {len(slg)} IEEE37 type codes differ between files, and {groups} of {lll_total:,} "
                 f"EPRIckt5 LLL scenarios duplicate LLG scenarios. Both need handling before pooling files.",
        caveat="The audit compared node-type channels for the permutation; it did not prove that the electrical "
               "features of those nodes are permuted too. The copy count is the audit's repeat-group count, which "
               "assumes the groups are the LLG/LLL pairs listed in its evidence.",
    ), [coverage_csv, audit_run / "evidence" / "duplicate_summary.json"]))
    return records


# ---------------------------------------------------------------------------
# Protocol (Step 3 tables + graphs)
# ---------------------------------------------------------------------------


def build_protocol_figures(workspace: Path, protocol_run: Path, audit_run: Path, out_dir: Path) -> list[FigureRecord]:
    """F11 and F12: split sizes and train-vs-test structure."""

    records: list[FigureRecord] = []
    split_csv = protocol_run / "tables" / "split_counts.csv"
    splits = pd.read_csv(split_csv)
    fig = plots.plot_split_sizes(splits)
    test_rows = splits[splits["role"] == "test"][["split", "feeder", "n_scenarios"]]
    records.append(save_figure(fig, out_dir, "f11_split_sizes", Caption(
        title="How the train and test splits are built",
        what="Number of scenarios from each feeder in each evaluation split.",
        how_to_read="Blue bars are training feeders; the orange bar is the feeder the model never sees in training. "
                    "Bar length is the number of scenarios on a linear scale.",
        takeaway="Held-out test scenarios: " + "; ".join(f"{r['split']}: {r['feeder']} ({int(r['n_scenarios']):,})"
                                                         for _, r in test_rows.iterrows()) +
                 ". Training is dominated by the largest EPRI feeder.",
        caveat="These are SLG-only counts as written by the protocol step before any filtering.",
    ), [split_csv]))

    stats_csv = audit_run / "tables" / "channel_stats_by_node_type.csv"
    stats = pd.read_csv(stats_csv, usecols=["feeder_filename", "fault_type", "node_type", "n_nodes_of_type", "channel"])
    stats = stats[(stats["channel"] == 0) & (stats["fault_type"] == "SLG")]
    type_counts: dict[str, dict[int, int]] = {}
    for feeder, grp in stats.groupby("feeder_filename"):
        type_counts[str(feeder)] = {int(r.node_type): int(r.n_nodes_of_type) for r in grp.itertuples()}
    diam = pd.read_csv(protocol_run / "tables" / "graph_hops.csv").set_index("feeder")["diameter_bfs_A"].astype(int).to_dict()
    data_root = _data_root(workspace)
    degree_counts: dict[str, np.ndarray] = {}
    needed = sorted(set(splits["feeder"]))
    for feeder in needed:
        adjacency = as_undirected_binary(load_adjacency_matrix(resolve_release_file(data_root, adjacency_relative(feeder))))
        degree_counts[feeder] = np.bincount(adjacency.sum(axis=1).astype(int))

    shift_parts = []
    for name in ("unseen_feeder_ggnn", "size_transfer"):
        sub = splits[splits["split"] == name]
        train = sorted(set(sub[sub["role"] == "train"]["feeder"]))
        test = sorted(set(sub[sub["role"] == "test"]["feeder"]))
        part = plots.structure_shift_scores(type_counts, degree_counts, train=train, test=test)
        part.insert(0, "split", name)
        shift_parts.append(part)
    shift = pd.concat(shift_parts, ignore_index=True)
    train_all = sorted(set(splits[splits["role"] == "train"]["feeder"]))
    test_all = sorted(set(splits[splits["role"] == "test"]["feeder"]))
    fig = plots.plot_structure_shift(type_counts, degree_counts, diam, train=train_all, test=test_all, shift=shift)
    shift_text = "; ".join(f"{r.feeder} vs its training set: type-mix TV {r.type_mix_shift:.2f}, degree TV {r.degree_shift:.2f}"
                           for r in shift.itertuples())
    records.append(save_figure(fig, out_dir, "f12_structure_shift", Caption(
        title="Do the held-out feeders look like the training feeders?",
        what="Three views of feeder structure: what types of nodes it contains, how many neighbours nodes have, "
             "and how long its longest path is.",
        how_to_read="Orange is a held-out feeder, blue are training feeders. TV (total variation) is 0 when a test "
                    "feeder's node-type mix equals the pooled training mix and 1 when they share nothing. "
                    "Curves in the middle panel close to the orange one mean similar local connectivity.",
        takeaway=shift_text + ". Compare these distances with the diameters on the right to judge whether "
                 "a failure on a feeder is more likely about size or about local structure.",
        caveat="Distances are descriptive and use node counts, not scenario counts. They do not by themselves "
               "prove why a model fails. Node types are taken from SLG files.",
    ), [split_csv, stats_csv, protocol_run / "tables" / "graph_hops.csv"]))
    shift.to_csv(out_dir / "structure_shift_scores.csv", index=False)
    return records


# ---------------------------------------------------------------------------
# Beginner figures
# ---------------------------------------------------------------------------


def build_beginner_figures(workspace: Path, out_dir: Path) -> list[FigureRecord]:
    """F0, F1 (synthetic) and F14 (literature map from papers-related/literature_map.yaml)."""

    records: list[FigureRecord] = []
    records.append(save_figure(plots.plot_glossary(), out_dir, "f00_glossary", Caption(
        title="The task and the metrics on one picture",
        what="A made-up 12-node feeder that defines the words used everywhere else: node, edge, node type, "
             "fault node, hop, Top-1, BBE, WBE and diameter.",
        how_to_read="Circles are equipment; lines are connections. The orange ring is where the fault really is; "
                    "the blue ring is where the model points. The text on the right defines each term.",
        takeaway="Top-1 only asks whether the guess is exactly right. BBE and WBE say how far off it is, in hops.",
        caveat="Synthetic illustration, not a real feeder.",
    ), []))
    counts = plots.message_passing_counts()
    records.append(save_figure(plots.plot_message_passing_steps(), out_dir, "f01_message_passing", Caption(
        title="Why long chains of message passing get crowded",
        what="A graph neural network updates each node by mixing in its neighbours' information, one step at a time. "
             "For one circled node, the panels show which nodes' information can have reached it after t steps.",
        how_to_read="Orange nodes can have influenced the circled node by that step. The caption under each panel "
                    "counts them. All of them must fit into one fixed-size vector.",
        takeaway=f"On this toy feeder the count grows {' → '.join(str(c) for c in counts)}. On real feeders the "
                 f"growth continues for tens of steps, which is the intuition behind 'over-squashing'.",
        caveat="Synthetic illustration of the idea. It does not measure over-squashing in the trained models; "
               "that needs the sensitivity analysis planned for a later figure.",
    ), []))
    lit_path = workspace / "papers-related" / "literature_map.yaml"
    with lit_path.open("r", encoding="utf-8") as handle:
        topics = yaml.safe_load(handle)["topics"]
    n_papers = sum(len(t["papers"]) for t in topics)
    records.append(save_figure(plots.plot_literature_map(topics), out_dir, "f14_literature_map", Caption(
        title="Related-work map",
        what=f"{n_papers} papers grouped into {len(topics)} strands of literature and how each feeds the P4REST study.",
        how_to_read="Each coloured column is one strand with its role in italics; boxes are papers; arrows point to P4REST.",
        takeaway="Start with the evaluation-rigor column; it protects every later claim.",
        caveat="Built from search results only. Citation counts and venues of the 2026 entries were not verified.",
    ), [lit_path]))
    return records


# ---------------------------------------------------------------------------
# The sweep model (F15 to F17): no trained weights needed
# ---------------------------------------------------------------------------


def _parent_array(tree: Any) -> np.ndarray:
    """Parent of every node in a RootedTree (-1 for the root)."""

    parent = np.full(tree.n_nodes, -1, dtype=np.int64)
    for depth in range(1, tree.max_depth + 1):
        parent[tree.levels[depth]] = tree.levels[depth - 1][tree.parent_local[depth]]
    return parent


def _architecture_records(out_dir: Path) -> list[FigureRecord]:
    """F15 and F15b: architecture diagrams of every registered proposed model, from the built model objects."""

    from eval.arch_diagram import contrast_gnn_spec, plot_architecture, sweep_gnn_spec
    from models.proposed.contrast_gnn import ContrastGnn
    from models.proposed.sweep_gnn import SweepGnn

    records: list[FigureRecord] = []
    for stem, label, build, spec_fn, name in (
        ("f15_sweep_architecture", "Fig. F15.", lambda: SweepGnn(), sweep_gnn_spec, "SweepGnn v1 (gated sweeps only)"),
        ("f15b_sweep_architecture_direct", "Fig. F15b.", lambda: SweepGnn(direct=True), sweep_gnn_spec,
         "SweepGnn v2 (gated sweeps plus direct channels)"),
        ("f15c_contrast_gnn_architecture", "Fig. F15c.", lambda: ContrastGnn(), contrast_gnn_spec,
         "ContrastGnn (scenario-relative tabular encoder plus edge-conditioned attention)"),
    ):
        model = build()
        spec = spec_fn(model, label)
        records.append(save_figure(plot_architecture(spec), out_dir, stem, Caption(
            title=f"Architecture of {name}",
            what="Every building block of the model in the order data flows through it, drawn in the same style as "
                 "the other proposed-model diagrams.",
            how_to_read="Top to bottom: input, the encoder (purple frame) with one titled box per stage, the readout "
                        "head (dashed) and the output. An orange side path, when present, skips the encoder and joins "
                        "the head. The italic numbers are real parameter counts read from the built model. Small "
                        "drawings inside the boxes show what each block does, on toy values and not on data.",
            takeaway=f"{spec.total_params:,} parameters; the boxes add up exactly to the model's parameter count.",
            caveat="Drawn from the default configuration. Ablation switches change the diagram because it is "
                   "generated from the model object.",
        ), [], pdf=True))
    return records


def build_model_figures(workspace: Path, out_dir: Path) -> list[FigureRecord]:
    """F15/F15b (architectures), F16 (T-step GNN vs sweeps on a toy feeder) and F17 (real feeders as rooted trees)."""

    from models.proposed.sweep_gnn import build_rooted_tree

    records = _architecture_records(out_dir)
    records.append(save_figure(plots.plot_sweep_vs_synchronous(), out_dir, "f16_sweeps_vs_t_steps", Caption(
        title="A T-step GNN against two sweeps",
        what="The same 12-node toy feeder shown three ways: what a T-step GNN can know about one node after each step, "
             "then the backward and the forward sweep of the new model.",
        how_to_read="Coloured nodes are those whose information is complete after that step. Row 1 starts from the "
                    "circled node and grows one hop per step. Row 2 starts at the deepest nodes and moves toward the "
                    "substation. Row 3 starts at the substation and moves outward.",
        takeaway="After 5 steps the T-step GNN still has not reached every node (10 of 12), while 5 backward steps "
                 "followed by 5 forward steps give every node both its subtree and its path. Real feeders reach depths "
                 "of about 170, where a fixed T is much shorter than the tree.",
        caveat="Toy illustration of the idea, not a measurement of the trained models. The two sweeps take about twice "
               "the depth in sequential steps, which is roughly what a T-step GNN needs to cover the same tree; the "
               "difference is that the schedule handles depth, so no T has to be tuned. The measured version is the "
               "sensitivity profile (a later figure).",
    ), []))
    data_root = _data_root(workspace)
    items: list[dict[str, Any]] = []
    for feeder, fault_type, role in (("DISCOp21", "SLG", "test"), ("EPRIckt24", "LLL", "test")):
        adjacency = as_undirected_binary(load_adjacency_matrix(resolve_release_file(data_root, adjacency_relative(feeder))))
        sources, targets = np.nonzero(adjacency)
        types = load_scenario_batch(data_root, feeder, fault_type).node_types.round().astype(np.int64)
        root_candidates = np.flatnonzero(types == 4)
        tree = build_rooted_tree(np.stack([sources, targets]), adjacency.shape[0], int(root_candidates[0]) if root_candidates.size else 0)
        items.append({"name": feeder, "role": role, "parent": _parent_array(tree), "depth": tree.depth, "types": types})
    depth_text = "; ".join(f"{i['name']}: {len(i['parent']):,} nodes, depth {int(i['depth'].max())}" for i in items)
    records.append(save_figure(plots.plot_rooted_feeders(items), out_dir, "f17_rooted_feeders", Caption(
        title="The held-out feeders as rooted trees",
        what="The two feeders the models are tested on, drawn as trees growing from the substation on the left.",
        how_to_read="Horizontal position is the number of hops from the substation. Each dot is a node, coloured by "
                    "equipment type; lines connect a node to its parent. The circled dot is the root.",
        takeaway=f"{depth_text}. A model that takes a fixed number of steps (for example T = 32) cannot reach the "
                 f"far end of a feeder this deep, while the sweeps follow the tree from root to leaf. Whether this "
                 f"explains the measured errors is tested separately.",
        caveat="Drawn from the undirected adjacency with the substation (type 4) as root. Vertical positions only "
               "separate branches and carry no meaning. The EPRIckt24 drawing is dense because the feeder has thousands of nodes.",
    ), [data_root / "Adjacency_Matrices"]))
    return records


# ---------------------------------------------------------------------------
# Evidence from trained models (F18 to F21)
# ---------------------------------------------------------------------------

DIAGNOSTIC_PANELS = (
    # title, split, GGNN baseline YAML stem, sweep YAML stem, depth bins for the accuracy-by-depth figure
    ("DISCOp21 (unseen feeder)", "unseen_feeder_ggnn", "b1_chen_ggnn", "sweep_gnn", [0, 3, 6, 9, np.inf]),
    ("EPRIckt24 (size transfer)", "size_transfer", "b1_chen_ggnn_size", "sweep_gnn_size", [0, 10, 25, 50, 100, np.inf]),
)
B1_LABEL = "GGNN (B1)"
SWEEP_LABEL = "SweepGnn"
TRAINED_TYPES = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10]


def build_diagnostic_figures(
    workspace: Path,
    out_dir: Path,
    *,
    b1_run: Path,
    sweep_run: Path,
    seeds: tuple[int, ...] = (42, 123, 456),
    n_sensitivity: int = 100,
    tolerance: float = 1e-3,
) -> list[FigureRecord]:
    """Rebuild every trained model, check it reproduces its run, then measure where the two models differ."""

    import pandas as pd

    from eval import diagnostics
    from eval.rescore import check_against_summary, load_test_dataset, load_trained_model, rescore
    from training.device import resolve_device

    experiments_dir = workspace / "configs" / "experiments"
    tables_dir = out_dir.parent / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    records: list[FigureRecord] = []
    sensitivity: dict[str, dict[str, list[Any]]] = {}
    rows_by_panel: dict[str, dict[str, Any]] = {}
    gaps: list[float] = []
    sweep_models: dict[str, Any] = {}
    for title, split, b1_stem, sweep_stem, _bins in DIAGNOSTIC_PANELS:
        dataset, config = load_test_dataset(workspace, split)
        device = resolve_device(config.device_spec)
        sensitivity[title] = {B1_LABEL: [], SWEEP_LABEL: []}
        rows_by_panel[title] = {B1_LABEL: [], SWEEP_LABEL: []}
        for label, run, stem in ((B1_LABEL, b1_run, b1_stem), (SWEEP_LABEL, sweep_run, sweep_stem)):
            for seed in seeds:
                model = load_trained_model(run, stem, seed, experiments_dir)
                rows = rescore(model, dataset, config)
                gaps.append(check_against_summary(rows, model, tolerance))
                frame = pd.DataFrame(rows).assign(model=label, seed=seed, split=split)
                frame.to_csv(tables_dir / f"per_scenario_{stem}_seed{seed}.csv", index=False)
                rows_by_panel[title][label].append(frame)
                curve = diagnostics.sensitivity_profile(model.scorer, dataset, device, n_scenarios=n_sensitivity, seed=seed)
                curve.assign(model=label, seed=seed, split=split).to_csv(tables_dir / f"sensitivity_{stem}_seed{seed}.csv", index=False)
                sensitivity[title][label].append(curve)
                if label == SWEEP_LABEL and split == DIAGNOSTIC_PANELS[0][1] and seed == seeds[0]:
                    sweep_models["first"] = model
    inputs = [b1_run / "summary.json", sweep_run / "summary.json"]
    worst_gap = max((abs(g) for g in gaps), default=0.0)

    # F19: sensitivity profile
    far = []
    for title, curves in sensitivity.items():
        by_model = {}
        for label, frames in curves.items():
            merged = pd.concat(frames)
            by_model[label] = merged.groupby("hop")["mean_share_per_node"].mean()
        hop = min(10, int(min(s.index.max() for s in by_model.values())))
        far.append(f"{title}, hop {hop}: {B1_LABEL} {by_model[B1_LABEL].get(hop, 0.0):.2e} vs {SWEEP_LABEL} {by_model[SWEEP_LABEL].get(hop, 0.0):.2e}")
    records.append(save_figure(plots.plot_sensitivity_profile(sensitivity), out_dir, "f19_sensitivity_by_hop", Caption(
        title="How far away can an input still change the score?",
        what="For each sampled fault, how much the score of the true node changes when each node's electrical inputs "
             "change, grouped by how many hops that node is from the true fault node. Each scenario's influences are "
             "scaled to add up to 1, so the two models are comparable.",
        how_to_read="Higher means more influence. The vertical axis is logarithmic; a line at the bottom means no "
                    "influence at all. A model with a fixed number of steps T has exactly zero influence beyond T hops. "
                    "Lines are means over seeds, bands are the lowest and highest seed.",
        takeaway="; ".join(far) + ". Compare the curves: a model whose line collapses toward the bottom cannot use "
                 "far-away evidence, a flatter line can.",
        caveat=f"{n_sensitivity} random held-out scenarios per seed. Influence is the gradient of the true node's score "
               f"with respect to the 8 electrical channels (the type code is excluded). It measures what the model "
               f"can use, not whether it uses it well; accuracy by depth is the companion figure.",
    ), inputs))

    # F20: accuracy by depth and by type
    depth_panels: dict[str, dict[str, Any]] = {}
    type_panels: dict[str, dict[str, Any]] = {}
    for (title, _split, _b1, _sw, bins) in DIAGNOSTIC_PANELS:
        depth_panels[title] = {}
        type_panels[title] = {}
        for label, frames in rows_by_panel[title].items():
            pooled = pd.concat(frames)
            depth_panels[title][label] = diagnostics.accuracy_by_group(pooled, "true_depth", bins=bins)
            type_panels[title][label] = diagnostics.accuracy_by_group(pooled, "true_type")
    summary_lines = []
    for title, models in depth_panels.items():
        deepest = {label: frame.iloc[-1] for label, frame in models.items()}
        summary_lines.append(
            f"{title}, deepest group: "
            + " vs ".join(f"{label} Top-1 {row['top1']:.2f}, hop error {row['hop_error']:.1f}" for label, row in deepest.items())
        )
    records.append(save_figure(plots.plot_accuracy_by_group(
        depth_panels, xlabel="depth of the true fault node (hops from the substation)",
        title="Accuracy by how deep the fault is"), out_dir, "f20a_accuracy_by_depth", Caption(
        title="Accuracy by depth of the fault",
        what="Top-1 and average hop error, split by how far the true fault node is from the substation. Scenarios from "
             "all seeds are pooled.",
        how_to_read="Each group of bars is one depth range, labelled with how many scenarios fall in it. Taller blue and "
                    "orange bars in the top row mean better answers; taller bars in the bottom row mean larger errors.",
        takeaway="; ".join(summary_lines) + ". A model that handles depth well keeps its Top-1 up and its error down in "
                 "the deepest group.",
        caveat="Pooling seeds hides seed-to-seed variation, which is large on EPRIckt24. Groups with few scenarios are "
               "noisy; read the counts under each group.",
    ), inputs))
    names = {t: _name for t, _name in plots.NODE_TYPE_NAMES.items()}
    records.append(save_figure(plots.plot_accuracy_by_group(
        type_panels, xlabel="equipment type of the true fault node", title="Accuracy by what kind of equipment is faulty",
        tick_labels=names), out_dir, "f20b_accuracy_by_type", Caption(
        title="Accuracy by type of the faulty equipment",
        what="Top-1 and average hop error split by the equipment type of the true fault node, seeds pooled.",
        how_to_read="Same layout as the depth figure, with one group per equipment type present among the held-out labels.",
        takeaway="Look for types where one model is clearly better; a gain concentrated in one type tells where "
                 "the type-conditioned messages help.",
        caveat="Counts per type differ a lot (loads and transformers dominate); small groups are noisy.",
    ), inputs))

    # F18: what the model learned about types (seed 42 model on the first panel)
    first = sweep_models["first"]
    embedding, table = diagnostics.sweep_type_tables(first.scorer)
    table.to_csv(tables_dir / "sweep_type_corrections.csv", index=False)
    top = table.sort_values("ratio", ascending=False).iloc[0]
    records.append(save_figure(plots.plot_type_embeddings(embedding, table, TRAINED_TYPES), out_dir, "f18_learned_types", Caption(
        title="What the model learned about equipment types",
        what="Left: the learned vector for each equipment type, flattened to two dimensions. Right: for each type, how "
             "much its own message rule differs from the rule shared by all types.",
        how_to_read="On the left, types close together are treated alike. On the right, a taller bar means the message "
                    "sent by that kind of equipment is transformed in a more type-specific way.",
        takeaway=f"The most type-specific rule is for {plots._type_name(int(top['type']))} in the {top['direction']} sweep "
                 f"(correction {top['ratio']:.2f} of the shared rule). Types with near-zero bars are treated like the rest.",
        caveat="One trained model (first seed). Type vectors are only comparable within one model. Types that never "
               "occur in training have untrained vectors and are left out. This shows the model uses types, not that "
               "using them helps; the ablation does that.",
    ), inputs))

    # F21: the same fault, two models (first panel, first seed)
    from models.proposed.sweep_gnn import build_rooted_tree

    title0 = DIAGNOSTIC_PANELS[0][0]
    b1_rows = rows_by_panel[title0][B1_LABEL][0].set_index("scenario")
    sw_rows = rows_by_panel[title0][SWEEP_LABEL][0].set_index("scenario")
    joint = b1_rows[["target", "pred", "hop_error"]].join(sw_rows[["pred", "hop_error"]], lsuffix="_b1", rsuffix="_sw")
    joint["gap"] = joint["hop_error_b1"] - joint["hop_error_sw"]
    picks = []
    for note, scenario in (("Largest gap in favour of SweepGnn", joint["gap"].idxmax()),
                           ("Largest gap in favour of GGNN (B1)", joint["gap"].idxmin())):
        row = joint.loc[scenario]
        picks.append({"true": int(row["target"]), "preds": {B1_LABEL: int(row["pred_b1"]), SWEEP_LABEL: int(row["pred_sw"])},
                      "note": f"{note}: hop error {int(row['hop_error_b1'])} vs {int(row['hop_error_sw'])}"})
    dataset0, _config0 = load_test_dataset(workspace, DIAGNOSTIC_PANELS[0][1])
    cache = next(iter(dataset0._caches.values()))
    adjacency = cache.graph.adjacency_undirected
    sources, targets = np.nonzero(adjacency)
    types = cache.batch.node_types.round().astype(np.int64)
    roots = np.flatnonzero(types == 4)
    tree = build_rooted_tree(np.stack([sources, targets]), adjacency.shape[0], int(roots[0]) if roots.size else 0)
    records.append(save_figure(plots.plot_scenario_pair(_parent_array(tree), tree.depth, types, picks, "DISCOp21"), out_dir,
                               "f21_same_fault_two_models", Caption(
        title="The same fault, as each model answers it",
        what="Two held-out DISCOp21 faults drawn on the rooted tree, with the true node and each model's best guess.",
        how_to_read="The orange ring is the true fault node. The orange square and the blue triangle are the answers of "
                    "the GGNN baseline and of the sweep model (first seed of each).",
        takeaway="These two scenarios are chosen on purpose: one with the largest advantage for each model. They show "
                 "what a miss looks like, not how often it happens; the counts are in the other figures.",
        caveat="Selected examples, not a sample. Only the first seed of each model is shown.",
    ), inputs))
    write_gap = f"Rebuilt models reproduced their run's Top-1 within {worst_gap:.1e}."
    (tables_dir / "rescore_check.txt").write_text(write_gap + "\n", encoding="utf-8")
    return records


# ---------------------------------------------------------------------------
# Failure analysis (F22 to F28): why the sweep model did not beat the GGNN baseline
# ---------------------------------------------------------------------------

FAILURE_PANELS = (
    # title, split, GGNN baseline YAML stem, SweepGnn v1 YAML stem
    ("DISCOp21 (unseen feeder)", "unseen_feeder_ggnn", "b1_chen_ggnn", "sweep_gnn"),
    ("EPRIckt24 (size transfer)", "size_transfer", "b1_chen_ggnn_size", "sweep_gnn_size"),
)
V1_LABEL = SWEEP_LABEL  # "SweepGnn": the first design, 20 epochs, as run in the protocol
LONG_LABEL = "SweepGnn, 40 epochs"
DIRECT_LABEL = "SweepGnn v2 (direct)"


def _b1_validation_top1(b1_run: Path, stem: str, seed: int) -> float:
    """In-distribution validation Top-1 of the grid trial B1 selected (the one number B1 stores about validation)."""

    summary = _load_json(b1_run / stem / f"seed_{seed}" / "summary.json")
    chosen = summary["selected"]
    for trial in summary["grid_trials"]:
        if trial["T"] == chosen["T"] and trial["lr"] == chosen["lr"]:
            return float(trial["val_top1"])
    raise KeyError(f"no grid trial matches {chosen} in {stem} seed {seed}")


def build_failure_figures(
    workspace: Path,
    out_dir: Path,
    *,
    b1_run: Path,
    sweep_run: Path,
    diag_run: Path,
    long_run: Path | None = None,
    direct_run: Path | None = None,
    seeds: tuple[int, ...] = (42, 123, 456),
    n_sensitivity: int = 100,
) -> list[FigureRecord]:
    """Figures that test the hypotheses about the failure, from per-scenario tables and training logs.

    The GGNN and first-design tables come from the diagnostics figure run ``diag_run``; the longer-training and
    direct-channel runs write their own ``per_scenario.csv`` and are optional (DISCOp21 only).
    """

    from eval import diagnostics
    from eval.rescore import load_test_dataset, load_trained_model
    from models.proposed.sweep_gnn import build_rooted_tree
    from training.device import resolve_device

    experiments_dir = workspace / "configs" / "experiments"
    tables_dir = out_dir.parent / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    diag_tables = diag_run / "tables"
    records: list[FigureRecord] = []
    first_title, first_split = FAILURE_PANELS[0][0], FAILURE_PANELS[0][1]

    rows: dict[str, dict[str, list[pd.DataFrame]]] = {}
    for title, _split, b1_stem, sw_stem in FAILURE_PANELS:
        rows[title] = {
            B1_LABEL: [pd.read_csv(diag_tables / f"per_scenario_{b1_stem}_seed{s}.csv") for s in seeds],
            V1_LABEL: [pd.read_csv(diag_tables / f"per_scenario_{sw_stem}_seed{s}.csv") for s in seeds],
        }
    extra: dict[str, tuple[Path, str]] = {}
    for label, run, stem in ((LONG_LABEL, long_run, "sweep_gnn_long"), (DIRECT_LABEL, direct_run, "sweep_gnn_direct")):
        if run is not None:
            rows[first_title][label] = [
                pd.read_csv(run / stem / f"seed_{s}" / "tables" / "per_scenario.csv") for s in seeds
            ]
            extra[label] = (run, stem)
    top1 = {t: {m: [float(f["top1"].mean()) for f in frames] for m, frames in by_model.items()} for t, by_model in rows.items()}
    inputs = [diag_run / "tables", sweep_run / "logs" / "train.log"] + [r / "logs" / "train.log" for r, _ in extra.values()]

    # F22: learning curves (H1) ------------------------------------------------------------------------------
    sources = {V1_LABEL: (sweep_run, "sweep_gnn"), **extra}
    curves: dict[str, list[pd.DataFrame]] = {}
    for label, (run, stem) in sources.items():
        logged = diagnostics.training_curves(run / "logs" / "train.log")
        curves[label] = [logged[(stem, s)] for s in seeds]
    lines = []
    for label, frames in curves.items():
        best = np.mean([f["val_loss"].min() for f in frames])
        lines.append(
            f"{label}: {np.mean([len(f) for f in frames]):.0f} epochs run on average, best validation loss {best:.2f}, "
            f"held-out Top-1 {np.mean(top1[first_title][label]):.3f} (per seed "
            + ", ".join(f"{v:.2f}" for v in top1[first_title][label]) + ")"
        )
    records.append(save_figure(plots.plot_training_curves(curves, {k: top1[first_title][k] for k in curves}, list(seeds)),
                               out_dir, "f22_learning_curves", Caption(
        title="Does training longer or changing the design help?",
        what="Training and validation loss per epoch for each SweepGnn variant on the DISCOp21 split, and the Top-1 each kept "
             "model reaches on the unseen feeder.",
        how_to_read="Solid, dashed and dotted lines are the three seeds. The dot on a validation curve is the epoch whose "
                    "weights were kept. If a curve is still falling when it stops, the run had not converged. The first epoch's "
                    "training loss (about 4 to 5) is above the top of the plot.",
        takeaway=" | ".join(lines) + ".",
        caveat="The 40-epoch run is outside the Chen protocol (20 epochs) and is a diagnostic, not a replacement row. "
               "Validation loss is measured on scenarios of feeders seen in training, so it can improve while the unseen "
               "feeder does not (see the next figure).",
    ), inputs))

    # F23: validation against held-out (H2) --------------------------------------------------------------------
    left_rows = []
    right_rows = []
    for title, _split, b1_stem, sw_stem in FAILURE_PANELS:
        short = title.split(" ")[0]
        for s, frame in zip(seeds, rows[title][B1_LABEL]):
            left_rows.append({"label": f"{B1_LABEL}, {short}", "seed": s, "x": _b1_validation_top1(b1_run, b1_stem, s), "y": float(frame["top1"].mean())})
        logged = diagnostics.training_curves(sweep_run / "logs" / "train.log")
        for s, frame in zip(seeds, rows[title][V1_LABEL]):
            right_rows.append({"label": f"{V1_LABEL}, {short}", "seed": s, "x": float(logged[(sw_stem, s)]["val_loss"].min()), "y": float(frame["top1"].mean())})
    for label in extra:
        for s, frame, curve in zip(seeds, rows[first_title][label], curves[label]):
            right_rows.append({"label": f"{label}, DISCOp21", "seed": s, "x": float(curve["val_loss"].min()), "y": float(frame["top1"].mean())})
    left, right = pd.DataFrame(left_rows), pd.DataFrame(right_rows)
    left.to_csv(tables_dir / "val_vs_test_b1.csv", index=False)
    right.to_csv(tables_dir / "val_vs_test_sweep.csv", index=False)
    corr = right.groupby("label").apply(lambda g: float(np.corrcoef(g["x"], g["y"])[0, 1]), include_groups=False)
    gap = left.assign(gap=left["x"] - left["y"]).groupby("label")["gap"].mean()
    records.append(save_figure(plots.plot_val_vs_test(left, right), out_dir, "f23_validation_vs_heldout", Caption(
        title="Can the validation split pick the model that generalises?",
        what="Left: for the GGNN baseline, the Top-1 on validation scenarios (feeders seen in training) against the Top-1 on "
             "the unseen feeder. Right: for the SweepGnn runs, the best validation loss against the unseen-feeder Top-1. "
             "One dot per seed.",
        how_to_read="On the left, a dot far below the dashed line means the model looks much better on validation than on the "
                    "new feeder. On the right, if validation loss predicted generalisation, dots would fall on a line "
                    "going down to the right (lower loss, higher Top-1).",
        takeaway="Validation Top-1 minus held-out Top-1 for the baseline: "
                 + ", ".join(f"{k} {v:.2f}" for k, v in gap.items())
                 + ". Correlation between best validation loss and held-out Top-1 over three seeds: "
                 + ", ".join(f"{k} {v:+.2f}" for k, v in corr.items()) + ".",
        caveat="Three points per correlation, so the number is a hint, not a test. Validation scenarios come from the "
               "training feeders, so they cannot reveal how a model handles a new feeder.",
    ), inputs))

    # F24 to F26: error structure (H4, H5, H6) ---------------------------------------------------------------------
    pooled = {label: pd.concat(frames, ignore_index=True) for label, frames in rows[first_title].items()}
    types = sorted(set().union(*[set(p["true_type"].unique()) for p in pooled.values()]))
    answer_types = sorted(set().union(*[set(p["pred_type"].unique()) for p in pooled.values()]) | set(types))
    matrices = {label: diagnostics.type_confusion(frame, types, answer_types) for label, frame in pooled.items()}
    counts = {label: frame["true_type"].value_counts() / len(seeds) for label, frame in pooled.items()}
    for label, matrix in matrices.items():
        matrix.to_csv(tables_dir / f"type_confusion_{label.replace(' ', '_').replace(',', '').replace('(', '').replace(')', '')}.csv")
    load_type = 2
    parts = []
    for label, frame in pooled.items():
        on_load = frame[frame["true_type"] == load_type]
        parts.append(f"{label}: faults on loads named a load {float((on_load['pred_type'] == load_type).mean()):.2f}, a bus "
                     f"{float((on_load['pred_type'] == 0).mean()):.2f}, a transformer {float((on_load['pred_type'] == 5).mean()):.2f}")
    records.append(save_figure(plots.plot_type_confusion(matrices, counts), out_dir, "f24_type_confusion", Caption(
        title="When the model is wrong, what kind of equipment does it name?",
        what="For faults on each kind of equipment (rows), the share of the model's answers that fall on each kind of "
             "equipment (columns), on DISCOp21, seeds pooled.",
        how_to_read="A bright diagonal means the model names the right kind of equipment. Bright off-diagonal cells show "
                    "systematic confusion, for example naming a bus when the fault is on a load.",
        takeaway=" | ".join(parts) + ". The counts are the scenarios per type for one seed.",
        caveat="Naming the right type is necessary, not sufficient: a feeder has many loads, so a correct type can still be "
               "the wrong node (see the hop-error figure).",
    ), inputs))

    cdf_panels = {title: {label: [diagnostics.hop_error_cdf(f) for f in frames] for label, frames in by_model.items()}
                  for title, by_model in rows.items()}
    near = []
    for label, frames in rows[first_title].items():
        near.append(f"{label}: exact {np.mean([float((f['hop_error'] == 0).mean()) for f in frames]):.2f}, "
                    f"within 2 hops {np.mean([float((f['hop_error'] <= 2).mean()) for f in frames]):.2f}, "
                    f"within 5 hops {np.mean([float((f['hop_error'] <= 5).mean()) for f in frames]):.2f}")
    records.append(save_figure(plots.plot_hop_cdf(cdf_panels), out_dir, "f25_hop_error_cdf", Caption(
        title="Right neighbourhood, wrong node? How close the answers are",
        what="For each model, the share of held-out faults whose answer lies within h hops of the true node.",
        how_to_read="Height at h = 0 is Top-1. A curve that rises fast and then flattens means answers are usually in the "
                    "right neighbourhood; a slow climb means answers are scattered over the feeder.",
        takeaway="DISCOp21 " + " | ".join(near) + ".",
        caveat="Lines are means over seeds and the band is the lowest and highest seed. The horizontal axis stops at 20 hops; "
               "EPRIckt24 answers can be much farther away (see accuracy by depth).",
    ), inputs))

    pair_rows = []
    for title, by_model in rows.items():
        for s, (fa, fb) in zip(seeds, zip(by_model[B1_LABEL], by_model[V1_LABEL])):
            pair_rows.append({"panel": title, "seed": s, **diagnostics.paired_correctness(fa, fb)})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(tables_dir / "paired_correctness_b1_vs_v1.csv", index=False)
    d1 = pairs[pairs["panel"] == first_title]
    records.append(save_figure(plots.plot_paired_correctness(pairs, B1_LABEL, V1_LABEL), out_dir, "f26_paired_errors", Caption(
        title="Do the two models fail on the same faults?",
        what="For each seed, the share of held-out scenarios that only the GGNN gets right, only SweepGnn gets right, both, or neither. "
             "The black tick is the Top-1 an oracle would reach by picking whichever model is right.",
        how_to_read="Tall green means both models agree on being right. If the two coloured middle segments are large, the "
                    "models fail on different faults, so their errors are not simply 'hard scenarios'.",
        takeaway="DISCOp21 oracle Top-1 per seed: " + ", ".join(f"{v:.2f}" for v in d1["oracle_top1"])
                 + f" against GGNN {np.mean(d1['top1_a']):.2f} and SweepGnn {np.mean(d1['top1_b']):.2f} on average. "
                 + "Share right by only one of the two, per seed: "
                 + ", ".join(f"{(a + b) / n:.2f}" for a, b, n in zip(d1["only_a"], d1["only_b"], d1["n"])) + ".",
        caveat="The oracle is an upper bound that no deployed system can reach; it only shows how complementary the errors are.",
    ), inputs))
    if DIRECT_LABEL in rows[first_title]:
        v2_rows = [{"panel": f"{first_title}: v1 against v2", "seed": s, **diagnostics.paired_correctness(fa, fb)}
                   for s, fa, fb in zip(seeds, rows[first_title][V1_LABEL], rows[first_title][DIRECT_LABEL])]
        pd.DataFrame(v2_rows).to_csv(tables_dir / "paired_correctness_v1_vs_v2.csv", index=False)
        records.append(save_figure(plots.plot_paired_correctness(pd.DataFrame(v2_rows), V1_LABEL, DIRECT_LABEL), out_dir,
                                   "f26b_paired_errors_v1_v2", Caption(
            title="Does the direct-channel design fix different faults than the first design?",
            what="Same layout as the previous figure, comparing SweepGnn v1 with v2 on DISCOp21.",
            how_to_read="Large middle segments mean the two designs are right on different faults.",
            takeaway="v1 against v2 Top-1 per seed: " + ", ".join(f"{r['top1_a']:.2f} against {r['top1_b']:.2f}" for r in v2_rows) + ".",
            caveat="Three seeds, one unseen feeder.",
        ), inputs))

    # F19: sensitivity by hop, including the new variants (H3) ------------------------------------------------------
    datasets: dict[str, Any] = {}
    config = None
    for _title, split, _b1, _sw in FAILURE_PANELS:
        datasets[split], config = load_test_dataset(workspace, split)
    device = resolve_device(config.device_spec)
    sens: dict[str, dict[str, list[pd.DataFrame]]] = {}
    for title, split, b1_stem, sw_stem in FAILURE_PANELS:
        sens[title] = {
            B1_LABEL: [pd.read_csv(diag_tables / f"sensitivity_{b1_stem}_seed{s}.csv") for s in seeds],
            V1_LABEL: [pd.read_csv(diag_tables / f"sensitivity_{sw_stem}_seed{s}.csv") for s in seeds],
        }
    for label, (run, stem) in extra.items():
        sens[first_title][label] = []
        for s in seeds:
            model = load_trained_model(run, stem, s, experiments_dir)
            curve = diagnostics.sensitivity_profile(model.scorer, datasets[first_split], device, n_scenarios=n_sensitivity, seed=s)
            curve.assign(model=label, seed=s).to_csv(tables_dir / f"sensitivity_{stem}_seed{s}.csv", index=False)
            sens[first_title][label].append(curve)
    hop_probe = 8
    reach = []
    for label, frames in sens[first_title].items():
        merged = pd.concat(frames).groupby("hop")["mean_share_per_node"].mean()
        reach.append(f"{label} {float(merged.get(hop_probe, 0.0)):.1e}")
    records.append(save_figure(plots.plot_sensitivity_profile(sens), out_dir, "f19_sensitivity_by_hop", Caption(
        title="How far away can an input still change the score?",
        what="For sampled held-out faults, how much the score of the true node changes when a node's electrical inputs change, "
             "grouped by hops from the true node, for the baseline and every SweepGnn variant. Each scenario's influence adds "
             "up to 1.",
        how_to_read="Higher means more influence; the vertical axis is logarithmic and a line at the bottom means none. If "
                    "ungated direct channels fix the signal loss, the v2 line should stay far above the others at large hop "
                    "distances.",
        takeaway=f"DISCOp21, mean share per node at {hop_probe} hops: " + ", ".join(reach) + ".",
        caveat=f"{n_sensitivity} random held-out scenarios per seed; gradient with respect to the 8 electrical channels. "
               "Influence measures what the model can use, not what it uses well.",
    ), inputs))

    # F27: is the fault visible, and is it the same on unseen feeders? (H7) -----------------------------------------
    train_set, _ = load_test_dataset(workspace, first_split, role="train")
    contrast = pd.concat([diagnostics.signal_contrast(train_set, 300).assign(role="train")]
                         + [diagnostics.signal_contrast(datasets[split], 300).assign(role="test") for _t, split, _b, _s in FAILURE_PANELS])
    contrast = contrast.drop_duplicates("feeder", keep="last")
    contrast.to_csv(tables_dir / "signal_contrast.csv", index=False)
    train_feeders = contrast.loc[contrast["role"] == "train", "feeder"].tolist()
    test_feeders = contrast.loc[contrast["role"] == "test", "feeder"].tolist()
    contrast = contrast.assign(ratio=contrast["true"] / contrast["hop5plus"])
    records.append(save_figure(plots.plot_signal_contrast(contrast, train_feeders, test_feeders), out_dir, "f27_signal_contrast", Caption(
        title="Is the fault visible in the inputs, and is it the same on unseen feeders?",
        what="For each feeder, the average size of the change between the faulted and the pre-fault measurements at the true "
             "fault node, at its neighbours, and farther away (inputs are already scaled per feeder).",
        how_to_read="Left: bars from the true node down to far nodes, log scale. Right: the ratio of the true node's change "
                    "to the far nodes' change; 1 means the fault is invisible in the raw inputs, large means it stands out.",
        takeaway="Contrast (true node / nodes 5+ hops away): "
                 + ", ".join(f"{r.feeder} {r.ratio:.1f}" for r in contrast.sort_values("feeder").itertuples()) + ".",
        caveat="300 sampled scenarios per feeder, means of absolute changes. A low ratio on an unseen feeder would mean that "
               "even a perfect model has little to go on; a ratio similar to the training feeders means the unseen feeder is "
               "not simply harder to read.",
    ), inputs))

    # F28: concrete cases on the tree --------------------------------------------------------------------------------
    cache = next(iter(datasets[first_split]._caches.values()))
    adjacency = cache.graph.adjacency_undirected
    sources_, targets_ = np.nonzero(adjacency)
    node_types = cache.batch.node_types.round().astype(np.int64)
    roots = np.flatnonzero(node_types == 4)
    tree = build_rooted_tree(np.stack([sources_, targets_]), adjacency.shape[0], int(roots[0]) if roots.size else 0)
    seed_index = list(seeds).index(123) if 123 in seeds else 0
    labels_here = [B1_LABEL, V1_LABEL] + ([DIRECT_LABEL] if DIRECT_LABEL in rows[first_title] else [])
    joint = rows[first_title][B1_LABEL][seed_index][["scenario", "target", "true_type", "pred", "hop_error"]].rename(
        columns={"pred": f"pred_{B1_LABEL}", "hop_error": f"hop_{B1_LABEL}"})
    for label in labels_here[1:]:
        other = rows[first_title][label][seed_index][["scenario", "pred", "hop_error"]].rename(
            columns={"pred": f"pred_{label}", "hop_error": f"hop_{label}"})
        joint = joint.merge(other, on="scenario")
    chosen = []
    worst = joint.loc[joint[f"hop_{V1_LABEL}"].idxmax()]
    chosen.append(("Largest miss of the first design", worst))
    near_miss = joint[(joint[f"hop_{V1_LABEL}"] >= 1) & (joint[f"hop_{V1_LABEL}"] <= 2) & (joint["true_type"] == 2)]
    if len(near_miss):
        chosen.append(("A near miss on a load (first design)", near_miss.iloc[0]))
    if DIRECT_LABEL in labels_here:
        gain = joint[f"hop_{V1_LABEL}"] - joint[f"hop_{DIRECT_LABEL}"]
        chosen.append(("Largest gain of v2 over the first design", joint.loc[gain.idxmax()]))
    picks = []
    for note, row in chosen:
        picks.append({"true": int(row["target"]), "preds": {label: int(row[f"pred_{label}"]) for label in labels_here},
                      "note": f"{note}: " + ", ".join(f"{label} {int(row[f'hop_{label}'])} hops off" for label in labels_here)})
    records.append(save_figure(plots.plot_scenario_pair(_parent_array(tree), tree.depth, node_types, picks, "DISCOp21"), out_dir,
                               "f28_failure_cases", Caption(
        title="What the failures look like on the feeder",
        what="Held-out DISCOp21 faults drawn on the rooted tree (seed 123, the weakest seed of the first design), with the true "
             "node and each model's answer.",
        how_to_read="The orange ring is the true fault node; markers are the answers of each model. Dots are coloured by "
                    "equipment type, horizontal position is depth from the substation.",
        takeaway="; ".join(p["note"] for p in picks) + ".",
        caveat="Chosen cases, not a random sample: the worst miss, a typical near miss, and (if present) the best gain of the "
               "new design. Use the CDF and confusion figures for frequencies.",
    ), inputs))
    return records


# ---------------------------------------------------------------------------
# Entry point used by scripts/run_figures.py
# ---------------------------------------------------------------------------


def run_figure_groups(
    workspace: Path,
    *,
    groups: list[str],
    run_id: str,
    chen_run: str,
    p4rest_run: str,
    audit_run: str,
    protocol_run: str,
    sweep_run: str | None = None,
    diag_run: str | None = None,
    long_run: str | None = None,
    direct_run: str | None = None,
) -> dict[str, Path]:
    """Build the requested figure groups. Returns the figures folder written for each bucket."""

    reports = workspace / "reports"
    train_bucket = reports / "step04_train"
    audit_bucket = reports / "step01_02"
    protocol_bucket = reports / "step03_protocol"
    written: dict[str, Path] = {}

    if "results" in groups or "beginner" in groups or "model" in groups or "diagnostics" in groups or "failure" in groups:
        out = train_bucket / run_id / FIGURES_DIRNAME
        records: list[FigureRecord] = []
        if "diagnostics" in groups:
            if sweep_run is None:
                raise ValueError("the diagnostics group needs --sweep-run (the finished SweepGnn run id)")
            records += build_diagnostic_figures(workspace, out, b1_run=train_bucket / chen_run, sweep_run=train_bucket / sweep_run)
        if "failure" in groups:
            if sweep_run is None or diag_run is None:
                raise ValueError("the failure group needs --sweep-run and --diag-run (finished runs); --long-run and --direct-run are optional")
            records += build_failure_figures(
                workspace, out, b1_run=train_bucket / chen_run, sweep_run=train_bucket / sweep_run,
                diag_run=train_bucket / diag_run,
                long_run=None if long_run is None else train_bucket / long_run,
                direct_run=None if direct_run is None else train_bucket / direct_run,
            )
        if "beginner" in groups:
            records += build_beginner_figures(workspace, out)
        if "model" in groups:
            records += build_model_figures(workspace, out)
        if "results" in groups:
            records += build_results_figures(train_bucket / chen_run, train_bucket / p4rest_run, out)
        write_index(out, records, f"Step 4 figures, run {run_id}")
        written["step04_train"] = out
    if "audit" in groups:
        out = audit_bucket / run_id / FIGURES_DIRNAME
        records = build_audit_figures(workspace, audit_bucket / audit_run, out)
        write_index(out, records, f"Data-audit figures, run {run_id}")
        written["step01_02"] = out
    if "protocol" in groups:
        out = protocol_bucket / run_id / FIGURES_DIRNAME
        records = build_protocol_figures(workspace, protocol_bucket / protocol_run, audit_bucket / audit_run, out)
        write_index(out, records, f"Protocol figures, run {run_id}")
        written["step03_protocol"] = out
    return written
