"""Complete the matched Raw9 versus F43 node-feature comparison on Table 2."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import subprocess
import sys
from time import sleep

import pandas as pd
import torch

from run_peer_paper_wrapup import (
    DEST as PAPER, Fit, Hub, ROOT, SEEDS, SPLITS, archived_fit, build_job, checked_state,
    cohort_path, evaluate, fit_job, fit_robustness_calibration, load_test_dataset,
    partition, recipe, relative, selected_score_path, sha256, study_inputs,
)
from peer_ablation_eval import CONDITIONS, atomic_csv, atomic_json, bootstrap_paired, read_scores
from peer_paper_report import arm_metric_summary, comparison, paired_delta, summarize_cells
from run_peer_zscore_followup import ARMS as Z_ARMS, DEST as Z_STUDY, read_json, verified_anchor


LOG = logging.getLogger("peer_raw9_followup")
DEST = PAPER.with_name("20261207-a1-raw9-f43")
ROWS = (4, 8, 7, 3)
RAW, FULL = "backbone_raw", "f43_full"
LABEL = "Full 43 − raw 9"
CONTRAST = comparison("A1", LABEL, FULL, RAW, ROWS)


def archive_full(row, seed, paper):
    if row in (3, 8):
        return Z_STUDY / "scores" / str(row) / f"{seed}.csv.gz", Z_ARMS
    return selected_score_path(PAPER, paper, row, FULL, seed), (FULL,)


def freeze(paper):
    if not all(read_json(root / "report_status.json")["complete"] for root in (PAPER, Z_STUDY)):
        raise ValueError("The parent studies must be complete")
    parent_digest = sha256(PAPER / "manifest.json")
    z_manifest = read_json(Z_STUDY / "manifest.json")
    if z_manifest["parent_manifest_sha256"] != parent_digest:
        raise ValueError("The A2 archive uses a different parent study")
    pinned = study_inputs() | {cohort_path(row) for row in SPLITS}
    pinned.update(recipe(pool).source_path for pool in (2, 3, 7, 8, 9))
    common_code = ("scripts/run_peer_paper_wrapup.py", "scripts/peer_ablation_eval.py",
                   "configs/train.yaml", "configs/protocol.yaml", "training/run.py",
                   "training/dataset.py", "training/batching.py", "training/robustness.py",
                   "models/proposed/contrast_gnn.py")
    pinned.update(ROOT / name for name in common_code)
    for path in pinned:
        if sha256(path) != paper["inputs"][relative(path)]["sha256"]:
            raise ValueError(f"Parent study input changed: {path}")
    references = {Z_STUDY / "manifest.json", PAPER / "arm_metrics.csv", PAPER / "paired_effects.csv"}
    for row in ROWS:
        for seed in SEEDS:
            path, _ = archive_full(row, seed, paper)
            references.add(path)
            if row == 4:
                fit = Fit(2, RAW, "linear", seed).path(PAPER)
                references.update((fit, fit.with_suffix(".json")))
            else:
                references.add(Z_STUDY / "partitions" / f"row{row}_{seed}.json")
    identity = {"parent_manifest_sha256": parent_digest, "rows": list(ROWS), "seeds": list(SEEDS),
                "runner_sha256": sha256(Path(__file__)),
                "references": {relative(path): sha256(path) for path in sorted(references)}}
    path = DEST / "manifest.json"
    if path.exists() and read_json(path) != identity:
        raise ValueError("Follow-up inputs differ from the frozen manifest")
    if not path.exists():
        atomic_json(path, identity)


def score_row(row, paper, device):
    pool = 2 if row == 4 else row
    cohort = read_json(cohort_path(row))
    hub = None
    dataset = None
    parts = []
    for seed in SEEDS:
        full_path, full_arms = archive_full(row, seed, paper)
        full = read_scores(full_path, full_arms, cohort)
        parts.append(full[full.arm.eq(FULL)].assign(seed=seed))
        path = DEST / "scores" / str(row) / f"{seed}.csv.gz"
        if not path.exists():
            job = Fit(pool, RAW, "linear", seed)
            if row == 4:
                state = checked_state(job.path(PAPER), job)
            else:
                if dataset is None:
                    dataset, config = load_test_dataset(ROOT, SPLITS[pool], role="train")
                fit, val, roster = partition(dataset, pool, seed, row == 7)
                prior = Z_STUDY / "partitions" / f"row{pool}_{seed}.json"
                if read_json(prior) != roster:
                    raise ValueError(f"F43 and Raw9 partitions differ in row {row}, seed {seed}")
                selected = fit_robustness_calibration(fit, seed=seed, deadband=False)
                split_data = fit, val, roster, selected
                if row in (3, 8):
                    verified_anchor(row, seed, paper, config, split_data)
                else:
                    anchor = Fit(pool, FULL, "linear", seed)
                    if checked_state(archived_fit(pool, FULL, seed), anchor)["selected"] != selected:
                        raise ValueError(f"F43 and Raw9 calibrations differ in row {row}, seed {seed}")
                fit_job(DEST, job, config, device, split_data)
                state = checked_state(job.path(DEST), job)
            model = build_job(job, recipe(pool), state["selected"])
            model.load_state_dict(state["weights"])
            model.to(device).eval()
            if hub is None:
                hub = Hub(row, cohort_path(row), device)
            evaluate(hub, path, lambda _host, x, edges: {RAW: model.encode(x, edges)})
            del model
        parts.append(read_scores(path, (RAW,), cohort).assign(seed=seed))
    return pd.concat(parts, ignore_index=True)


def publish_row(row, frame):
    cells = []
    summarize_cells(frame, "backbone", row, cells)
    means = arm_metric_summary(pd.DataFrame(cells))
    effects = []
    for metric in ("top1", "bbe_norm"):
        delta = paired_delta(frame, CONTRAST, metric, {})
        for condition, group in delta.groupby("condition"):
            effects.append({"row": row, "condition": condition, "metric": metric,
                            **bootstrap_paired(group, len(ROWS) * len(CONDITIONS) * 2)})
    path = DEST / "tables"
    path.mkdir(parents=True, exist_ok=True)
    atomic_csv(path / f"row{row}_metrics.csv", means)
    atomic_csv(path / f"row{row}_effects.csv", pd.DataFrame(effects))
    LOG.info("Published Raw9/F43 results for row %s", row)


def publish():
    means = pd.read_csv(PAPER / "arm_metrics.csv", dtype={"condition": str})
    effects = pd.read_csv(PAPER / "paired_effects.csv", dtype={"condition": str})
    metrics = [means.loc[means.scope.eq("backbone") & ~means.row.isin(ROWS) & means.arm.isin((RAW, FULL))]]
    effect_cols = ["row", "condition", "metric", "effect_pp", "n_locations", "n_events",
                   "ci_low", "ci_high", "adjusted_low", "adjusted_high"]
    paired = [effects.loc[effects.study.eq("A1") & effects.contrast.eq(LABEL), effect_cols]
              .assign(adjustment_family="parent_representation")]
    finished = []
    for row in ROWS:
        path = DEST / "tables" / f"row{row}_effects.csv"
        if path.exists():
            metrics.append(pd.read_csv(path.with_name(f"row{row}_metrics.csv"), dtype={"condition": str}))
            paired.append(pd.read_csv(path, dtype={"condition": str}).assign(adjustment_family="new_split_extension"))
            finished.append(row)
    means = pd.concat(metrics, ignore_index=True).sort_values(["row", "condition", "arm"])
    effects = pd.concat(paired, ignore_index=True).sort_values(["row", "condition", "metric"])
    assert not means.duplicated(["row", "condition", "arm"]).any()
    assert not effects.duplicated(["row", "condition", "metric"]).any()
    atomic_csv(DEST / "arm_metrics.csv", means)
    atomic_csv(DEST / "paired_effects.csv", effects)
    top = means.set_index(["row", "condition", "arm"]).top1_mean
    gain = effects[effects.metric.eq("top1")].set_index(["row", "condition"]).effect_pp
    lines = [
        "# Raw versus engineered node features",
        "",
        "Both arms share the PeerGNN backbone, device-type pathways, and 17 edge features.",
        "Entries are mean Top-1 across three training seeds. Noisy entries average three Gaussian draws within seed.",
        "The difference F43 minus Raw9 is in percentage points.",
        "",
        "| Split | Raw9 clean | F43 clean | Δ clean (pp) | Raw9 20 dB | F43 20 dB | Δ 20 dB (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in SPLITS:
        cells = []
        for condition in ("clean_full", "20"):
            if (row, condition) in gain:
                cells.extend((f"{top.loc[(row, condition, RAW)]:.2%}", f"{top.loc[(row, condition, FULL)]:.2%}",
                              f"{gain.loc[(row, condition)]:+.2f}"))
            else:
                cells.extend(("Pending",) * 3)
        lines.append(f"| {'4/5' if row == 4 else row} | {' | '.join(cells)} |")
    tmp = DEST / "paper_table.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(DEST / "paper_table.md")
    pending = sorted(set(ROWS) - set(finished))
    if not pending and (len(means) != len(SPLITS) * len(CONDITIONS) * 2 or len(effects) != len(means)):
        raise ValueError("Incomplete final Table 2 comparison")
    atomic_json(DEST / "report_status.json", {"complete": not pending, "finished_rows": sorted(finished),
                                             "pending_rows": pending})
    return tuple(finished)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", choices=ROWS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    paper = read_json(PAPER / "manifest.json")
    if args.rows:
        if not (DEST / "manifest.json").exists():
            raise ValueError("Start the coordinator to verify and lock the study inputs")
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        device = torch.device("cuda")
        for row in args.rows:
            if not (DEST / "tables" / f"row{row}_effects.csv").exists():
                publish_row(row, score_row(row, paper, device))
        return

    freeze(paper)
    completed = publish()
    batches = ([r for r in ROWS if r != 3 and r not in completed],
               [r for r in ROWS if r == 3 and r not in completed])
    workers = [subprocess.Popen([sys.executable, "-u", "-B", str(Path(__file__).resolve()),
                                "--rows", *map(str, group)]) for group in batches if group]
    while any(worker.poll() is None for worker in workers):
        sleep(5)
        available = tuple(row for row in ROWS if (DEST / "tables" / f"row{row}_effects.csv").exists())
        if completed != available:
            completed = publish()
    publish()
    if any(worker.returncode != 0 for worker in workers):
        raise RuntimeError("A Raw9 worker failed. See the worker log and resume this runner.")


if __name__ == "__main__":
    main()
