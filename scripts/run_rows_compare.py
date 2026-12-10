#!/usr/bin/env python3
"""Compare GGNN, GraphSAGE, GAT (raw9 and 43 features) and PeerGNN across Chen Table 2 rows, next to the published numbers.

Reads existing run folders only (no training). Writes reports/rows_compare/<utc run id>/:
  - rows_compare.md : one table per metric (top-1, top-3, top-5, F1, BBE, WBE), plus the epoch-budget table
  - rows_compare.csv: long table, one line per (row, model, metric)
  - per_seed.csv    : every seed of every run used, with all metrics
PeerGNN = contrast_gnn in code and configs (display name only).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from eval.contrast_report import METRICS, RunRef, paper_reference, read_seed_metrics  # noqa: E402
from eval.figure_jobs import run_id_now  # noqa: E402

# Run folders under reports/step04_train, as "<run id>/<yaml stem>". Batch 32 (configs/train.yaml), 3 seeds each.
SAGE_RUN = "20261112T042649Z"  # queue 1: rows 2, 6, 7, 8, 9, size
GAT_RUN_A = "20261112T042723Z"  # queue 2: row 2, row 6
GAT_RUN_B = "20261112T042649Z"  # queue 1: rows 7, 8, 9, size
GGNN_F43_RUN = "20261112T085807Z"  # rows 6-9
GGNN_F43_SIZE_RUN = "20261112T085809Z"  # size

RUNS = (
    # GGNN, raw9 (the nine released channels). Paper GGNN = raw9, so these are our reproduction of that column.
    RunRef(2, "GGNN raw9", "20261104T060039Z/b1_chen_ggnn_4feeders"),
    RunRef(3, "GGNN raw9", "20261029T042653Z/b1_chen_ggnn"),
    RunRef(4, "GGNN raw9", "20261029T042653Z/b1_chen_ggnn_size"),
    # GraphSAGE, raw9
    RunRef(2, "GraphSAGE raw9", "20261111T053758Z/b4_chen_sage_4feeders"),
    RunRef(3, "GraphSAGE raw9", "20261111T053758Z/b4_chen_sage"),
    # GAT, raw9
    RunRef(2, "GAT raw9", "20261111T053758Z/b3_chen_gat_4feeders"),
    RunRef(3, "GAT raw9", "20261111T053758Z/b3_chen_gat"),
    # GraphSAGE, 43 features
    RunRef(3, "GraphSAGE f43", "20261111T170733Z/b4_chen_sage_f43"),
    RunRef(2, "GraphSAGE f43", f"{SAGE_RUN}/b4_chen_sage_f43_4feeders"),
    RunRef(4, "GraphSAGE f43", f"{SAGE_RUN}/b4_chen_sage_f43_size"),
    RunRef(6, "GraphSAGE f43", f"{SAGE_RUN}/b4_chen_sage_f43_row6"),
    RunRef(7, "GraphSAGE f43", f"{SAGE_RUN}/b4_chen_sage_f43_row7"),
    RunRef(8, "GraphSAGE f43", f"{SAGE_RUN}/b4_chen_sage_f43_row8"),
    RunRef(9, "GraphSAGE f43", f"{SAGE_RUN}/b4_chen_sage_f43_row9"),
    # GAT, 43 features
    RunRef(3, "GAT f43", "20261112T023047Z/b3_chen_gat_f43"),
    RunRef(2, "GAT f43", f"{GAT_RUN_A}/b3_chen_gat_f43_4feeders"),
    RunRef(4, "GAT f43", f"{GAT_RUN_B}/b3_chen_gat_f43_size"),
    RunRef(6, "GAT f43", f"{GAT_RUN_A}/b3_chen_gat_f43_row6"),
    RunRef(7, "GAT f43", f"{GAT_RUN_B}/b3_chen_gat_f43_row7"),
    RunRef(8, "GAT f43", f"{GAT_RUN_B}/b3_chen_gat_f43_row8"),
    RunRef(9, "GAT f43", f"{GAT_RUN_B}/b3_chen_gat_f43_row9"),
    # GGNN, 43 features (row 3 seeds 42/123 and 456 come from two run folders)
    RunRef(3, "GGNN f43", "20261111T013748Z/b1_chen_ggnn_f43"),
    RunRef(3, "GGNN f43", "20261111T053758Z/b1_chen_ggnn_f43_seed456"),
    RunRef(2, "GGNN f43", "20261111T053758Z/b1_chen_ggnn_f43_4feeders"),
    RunRef(4, "GGNN f43", f"{GGNN_F43_SIZE_RUN}/b1_chen_ggnn_f43_size"),
    RunRef(6, "GGNN f43", f"{GGNN_F43_RUN}/b1_chen_ggnn_f43_row6"),
    RunRef(7, "GGNN f43", f"{GGNN_F43_RUN}/b1_chen_ggnn_f43_row7"),
    RunRef(8, "GGNN f43", f"{GGNN_F43_RUN}/b1_chen_ggnn_f43_row8"),
    RunRef(9, "GGNN f43", f"{GGNN_F43_RUN}/b1_chen_ggnn_f43_row9"),
    # PeerGNN (contrast_gnn in code; computes its own 43 features), same runs as eval/contrast_report.DEFAULT_RUNS
    RunRef(2, "PeerGNN", "20261104T094817Z/contrast_gnn_4feeders"),
    RunRef(3, "PeerGNN", "20261104T094817Z/contrast_gnn"),
    RunRef(4, "PeerGNN", "20261105T222510Z/contrast_gnn_size"),
    RunRef(6, "PeerGNN", "20261105T222510Z/contrast_gnn_row6"),
    RunRef(7, "PeerGNN", "20261105T222510Z/contrast_gnn_row7"),
    RunRef(8, "PeerGNN", "20261105T222510Z/contrast_gnn_row8"),
    RunRef(9, "PeerGNN", "20261105T222510Z/contrast_gnn_row9"),
    # PeerGNN without absolute depth (use_depth false, graph layers kept): contrast_gnn_nodepth*.yaml
    RunRef(2, "PeerGNN no-depth", "20261121T035737Z/contrast_gnn_nodepth_4feeders"),
    RunRef(3, "PeerGNN no-depth", "20261118T082742Z/contrast_gnn_nodepth"),
    RunRef(4, "PeerGNN no-depth", "20261118T013718Z/contrast_gnn_nodepth_row4"),
    RunRef(6, "PeerGNN no-depth", "20261118T162953Z/contrast_gnn_nodepth_row6"),
    RunRef(7, "PeerGNN no-depth", "20261118T081106Z/contrast_gnn_nodepth_row7"),
    RunRef(8, "PeerGNN no-depth", "20261118T163154Z/contrast_gnn_nodepth_row8"),
    RunRef(9, "PeerGNN no-depth", "20261118T164001Z/contrast_gnn_nodepth_row9"),
    # PeerGNN ablations on row 4 and row 7 (no edges; depth only)
    RunRef(4, "PeerGNN no-edge", "20261118T003453Z/contrast_gnn_noedge_row4"),
    RunRef(7, "PeerGNN no-edge", "20261118T002953Z/contrast_gnn_noedge_row7"),
    RunRef(4, "PeerGNN depth-only", "20261118T010616Z/contrast_gnn_depthonly_row4"),
    # PeerRerank: PeerGNN shortlist (top 16) + pairwise reranker, with absolute depth (use_depth true)
    RunRef(3, "PeerRerank", "20261118T040509Z/peer_rerank"),
    RunRef(4, "PeerRerank", "20261118T052814Z/peer_rerank_size"),
    RunRef(7, "PeerRerank", "20261118T040351Z/peer_rerank_row7"),
    RunRef(4, "PeerRerank no-edge", "20261118T042902Z/peer_rerank_noedge_row4"),
    RunRef(7, "PeerRerank no-edge", "20261118T035556Z/peer_rerank_noedge_row7"),
    # Deep GCN (node-level Chebyshev baseline, B7): raw9 and 43 features; rows 3 and 4 only so far
    RunRef(3, "Deep GCN raw9", "20261118T091237Z/b7_deep_gcn"),
    RunRef(3, "Deep GCN f43", "20261118T091238Z/b7_deep_gcn_f43"),
    RunRef(4, "Deep GCN raw9", "20261118T164922Z/b7_deep_gcn_size"),
    RunRef(4, "Deep GCN f43", "20261118T164923Z/b7_deep_gcn_f43_size"),
)

OURS = (
    "GGNN raw9", "GraphSAGE raw9", "GAT raw9",
    "GGNN f43", "GraphSAGE f43", "GAT f43",
    "PeerGNN", "PeerGNN no-depth", "PeerGNN no-edge", "PeerGNN depth-only",
    "PeerRerank", "PeerRerank no-edge",
    "Deep GCN raw9", "Deep GCN f43",
)
SPLIT_NAMES = {
    2: "unseen_feeder (4 train feeders, DISCOp21 SLG)",
    3: "unseen_feeder_ggnn (5 train feeders, DISCOp21 SLG)",
    4: "size_transfer (EPRIckt24 SLG)",
    5: "size_transfer (EPRIckt24 SLG), GGNN + features",
    6: "SLG -> LLG (EPRIckt24)",
    7: "LL -> LLG (EPRIckt24)",
    8: "LLL -> LLG (EPRIckt24)",
    9: "LLG -> LLL (EPRIckt24)",
}
ROWS = (2, 3, 4, 5, 6, 7, 8, 9)
METRIC_TITLES = {
    "top1": "Top-1 accuracy",
    "top3": "Top-3 accuracy",
    "top5": "Top-5 accuracy",
    "f1_weighted": "F1 (weighted)",
    "bbe_norm": "BBE (diameter-normalised)",
    "wbe_norm": "WBE (diameter-normalised)",
}
# Paper columns: row 2 is the paper's Random Forest, rows 3/4/6-9 are its GGNN (raw9), row 5 is GGNN + features.
PAPER_COLUMNS = (
    ("Paper RF", 2, "RF"),
    ("Paper GGNN raw9", None, "GGNN"),
    ("Paper GGNN + features", 5, "GGNN + features"),
)


def fmt(mean: float | None, std: float | None, n: int | None = None) -> str:
    if mean is None or pd.isna(mean):
        return "—"
    text = f"{mean:.3f}" if std is None or pd.isna(std) else f"{mean:.3f} ± {std:.3f}"
    return f"{text} (n={n})" if n is not None else text


def cell(seeds: pd.DataFrame, row: int, model: str, metric: str) -> tuple[float | None, float | None, int]:
    sub = seeds[(seeds["row"] == row) & (seeds["variant"] == model)][metric].dropna()
    n = int(sub.shape[0])
    if n == 0:
        return None, None, 0
    return float(sub.mean()), (float(sub.std(ddof=1)) if n > 1 else 0.0), n


def paper_value(paper: pd.DataFrame, row: int, label: str, metric: str) -> tuple[float | None, float | None]:
    sub = paper[(paper["row"] == row) & (paper["model"] == label) & (paper["metric"] == metric)]
    if sub.empty:
        return None, None
    return float(sub["mean"].iloc[0]), float(sub["std"].iloc[0])


def stop_reasons(reports: Path, ref: RunRef) -> list[tuple[int, str, int | None]]:
    """Per seed: (seed, "early stop" or "hit cap", epochs run) read from the run's train.log."""

    stem = ref.location.split("/")[-1]
    log = reports / ref.location.split("/")[0] / "logs" / "train.log"
    if not log.exists():
        return []
    current, last_epoch, stopped_at, out, done = None, None, {}, [], set()
    for line in log.read_text(encoding="utf8", errors="ignore").splitlines():
        if " start " in line and " stem=" in line:
            current = line.split(" stem=")[1].split()[0]
            last_epoch = None
            continue
        if current != stem:
            continue
        if " epoch=" in line and " val_loss=" in line:
            last_epoch = int(line.split(" epoch=")[1].split()[0])
        if "early stop at epoch=" in line:
            stopped_at[stem] = int(line.split("early stop at epoch=")[1].split()[0])
        if " wrote " in line and " top1=" in line and "seed_" in line:
            seed = int(line.split("seed_")[1].split()[0])
            if seed in done:
                continue
            done.add(seed)
            reason = "early stop" if stopped_at.get(stem) == last_epoch else "hit cap"
            out.append((seed, reason, last_epoch))
            stopped_at.pop(stem, None)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", default="reports/step04_train", help="Folder holding the step04 run folders.")
    parser.add_argument("--out", default=None, help="Output folder. Defaults to reports/rows_compare/<utc run id>.")
    args = parser.parse_args()
    reports = (REPO_ROOT / args.reports).resolve()
    out_dir = Path(args.out).resolve() if args.out else REPO_ROOT / "reports" / "rows_compare" / run_id_now()
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = pd.concat([read_seed_metrics(reports, ref) for ref in RUNS], ignore_index=True)
    seeds = seeds[seeds["variant"].isin(OURS)].reset_index(drop=True)
    seeds.to_csv(out_dir / "per_seed.csv", index=False)

    paper = paper_reference()
    csv_rows = []
    lines = [
        "# Chen Table 2: all metrics, GGNN raw9 (paper and ours), GraphSAGE, GAT, GGNN and PeerGNN with 43 features",
        "",
        "Batch 32, 3 seeds (42/123/456) per run. Ours: mean ± sample std over seeds, n = seeds found. Paper: Chen et al. 2026 Table 2 (mean ± std).",
        "PeerGNN = `contrast_gnn` in code and configs (display name only). “—” means not run or not in the paper.",
        "",
    ]
    for metric, title in METRIC_TITLES.items():
        lines += [f"## {title}", "",
                  "| Row | Split | " + " | ".join(name for name, _, _ in PAPER_COLUMNS) + " | " + " | ".join(OURS) + " |",
                  "|---|---|" + "---|" * (len(PAPER_COLUMNS) + len(OURS))]
        for row in ROWS:
            paper_cells = []
            for name, only_row, label in PAPER_COLUMNS:
                applies = (only_row == row) if only_row is not None else (row in (3, 4, 6, 7, 8, 9))
                if label == "GGNN + features":
                    applies = row == 5
                if not applies:
                    paper_cells.append("—")
                    continue
                pm, ps = paper_value(paper, row, label, metric)
                paper_cells.append(fmt(pm, ps))
                csv_rows.append({"row": row, "model": name, "metric": metric, "mean": pm, "std": ps, "n_seeds": None})
            our_cells = []
            for model in OURS:
                mean, std, n = cell(seeds, row, model, metric)
                our_cells.append(fmt(mean, std, n) if n else "—")
                csv_rows.append({"row": row, "model": model, "metric": metric, "mean": mean, "std": std, "n_seeds": n})
            lines.append(f"| {row} | {SPLIT_NAMES[row]} | " + " | ".join(paper_cells) + " | " + " | ".join(our_cells) + " |")
        lines.append("")

    lines += [
        "## Epoch budget",
        "",
        "Fits that stopped at the 20-epoch cap (no early stop) vs. stopped by early stopping. Epoch cap is 20 with patience 3 for every run here.",
        "",
        "| Model | Row | Fits | Hit 20-epoch cap | Epochs per seed |",
        "|---|---|---|---|---|",
    ]
    for model in OURS:
        for row in ROWS:
            refs = [r for r in RUNS if r.variant == model and r.row == row]
            fits = [f for ref in refs for f in stop_reasons(reports, ref)]
            if not fits:
                continue
            capped = sum(1 for _, reason, _ in fits if reason == "hit cap")
            eps = ", ".join(str(e) for _, _, e in sorted(fits))
            lines.append(f"| {model} | {row} | {len(fits)} | {capped} | {eps} |")
    lines += ["", "Per-seed values for every metric (incl. hop-based BBE/WBE) are in per_seed.csv next to this file."]

    (out_dir / "rows_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(out_dir / "rows_compare.csv", index=False)
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
