"""Extend the matched A2 z-score comparison to the remaining benchmark rows."""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd
import torch

from run_peer_paper_wrapup import (
    DEST as PAPER, Fit, Hub, MECHANISM_ROWS, ROOT, SEEDS, SPLITS, build_job, checked_state,
    cohort_path, evaluate, fit_job, fit_robustness_calibration, load_test_dataset, partition,
    read_scores, recipe, relative, selected_score_path, sha256, study_inputs,
)
from peer_ablation_eval import CONDITIONS, atomic_csv, atomic_json, bootstrap_paired
from peer_paper_report import arm_metric_summary, comparison, paired_delta, summarize_cells
from training.batching import AdaptiveBatcher


LOG = logging.getLogger("peer_zscore_followup")
DEST = PAPER.with_name("20261206-a2-zscore")
ROWS = (4, 8, 7, 3)
ARMS = ("f43_full", "global_z", "no_type_z")
DISPLAY = ("Within-type z", "Global z", "Without z-score")
CONTRASTS = ((0, 1), (0, 2), (1, 2))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze():
    paper = read_json(PAPER / "manifest.json")
    if not read_json(PAPER / "report_status.json")["complete"]:
        raise ValueError("The parent A2 study has not completed")
    pinned = study_inputs() | {cohort_path(row) for row in SPLITS}
    pinned.update(recipe(pool).source_path for pool in (2, 3, 7, 8, 9))
    pinned.update(ROOT / path for path in (
        "scripts/run_peer_paper_wrapup.py", "scripts/peer_ablation_eval.py",
        "configs/train.yaml", "configs/protocol.yaml", "training/run.py",
        "training/dataset.py", "training/batching.py", "models/proposed/contrast_gnn.py",
    ))
    for path in pinned:
        if sha256(path) != paper["inputs"][relative(path)]["sha256"]:
            raise ValueError(f"Parent study input has changed: {path}")
    receipt = {
        "parent_manifest_sha256": sha256(PAPER / "manifest.json"),
        "runner_sha256": sha256(ROOT / "scripts/run_peer_zscore_followup.py"),
        "rows": list(ROWS), "seeds": list(SEEDS), "arms": list(ARMS),
    }
    path = DEST / "manifest.json"
    if path.exists() and read_json(path) != receipt:
        raise ValueError("The follow-up inputs differ from its frozen manifest")
    atomic_json(path, receipt)
    return paper


def verified_anchor(row, seed, paper, config, split_data):
    """Use the archived raw Linear backbone after checking the matched recipe."""
    fit, val, _, selected = split_data
    ref = paper["references"][f"{row}/{seed}"]["linear"]
    spec = recipe(row)
    path = ROOT / ref["weights"]
    summary_path = ROOT / ref["summary"]
    if (sha256(path) != ref["sha256"] or sha256(summary_path) != paper["inputs"][ref["summary"]]["sha256"]
            or relative(spec.source_path) != ref["config"]):
        raise ValueError(f"Historical Linear checkpoint provenance differs for row {row}, seed {seed}")
    meta = read_json(summary_path)
    expected = {
        "seed": seed, "split": SPLITS[row], "protocol": spec.protocol, "n_train": len(fit),
        "val_fraction": spec.val_fraction, "val_split": spec.val_split, "val_feeders": list(spec.val_feeders),
        "device": "cuda", "T": spec.message_steps, "grid_trials": [],
    }
    batcher = AdaptiveBatcher(config.batch_size_scenarios, config.node_slot_budget,
                              spec.message_steps, config.eval_batch_multiplier)
    for dataset, training in ((fit, True), (val, False)):
        for feeder, fault in dataset.grouped_local_indices():
            batcher.batch_size(feeder, dataset.feeder_cache(feeder, fault).batch.n_nodes, training=training)
    expected["batch_sizes"] = batcher.snapshot()
    if (any(meta[k] != value for k, value in expected.items())
            or set(meta["train_feeders"]) != fit.feeders() or meta["selected"] != selected
            or meta["yaml_gaps"]["epochs"] != spec.epochs or meta["yaml_gaps"]["patience"] != spec.patience
            or meta["yaml_gaps"]["retrain_full"] != spec.retrain_full
            or meta["yaml_gaps"]["node_slot_budget"] != config.node_slot_budget
            or spec.retrain_full or spec.grid is not None):
        raise ValueError(f"Historical refit recipe does not match the follow-up for row {row}, seed {seed}")
    return {"selected": selected, "weights": torch.load(path, weights_only=True, map_location="cpu")}


def score_row(row, paper, device):
    pool = 2 if row == 4 else row
    hub = Hub(row, cohort_path(row), device)
    cohort = read_json(cohort_path(row))
    if row != 4:
        dataset, config = load_test_dataset(ROOT, SPLITS[pool], role="train")
    pieces = []
    for seed in SEEDS:
        path = DEST / "scores" / str(row) / f"{seed}.csv.gz"
        archive_path = selected_score_path(PAPER, paper, row, "f43_full", seed) if row in (4, 7) else None
        arms = ARMS[1:] if archive_path else ARMS
        if not path.exists():
            models = {}
            if row != 4:
                fit, val, roster = partition(dataset, pool, seed, row == 7)
                selected = fit_robustness_calibration(fit, seed=seed, deadband=False)
                split_data = fit, val, roster, selected
                atomic_json(DEST / "partitions" / f"row{pool}_{seed}.json", roster)
            for arm in arms:
                job = Fit(pool, arm, "linear", seed)
                if row == 4:
                    state = checked_state(job.path(PAPER), job)
                elif arm == "f43_full":
                    state = verified_anchor(row, seed, paper, config, split_data)
                else:
                    fit_job(DEST, job, config, device, split_data)
                    state = checked_state(job.path(DEST), job)
                model = build_job(job, recipe(pool), state["selected"])
                model.load_state_dict(state["weights"])
                models[arm] = model.to(device).eval()
            evaluate(hub, path, lambda _host, x, edges: {arm: model.encode(x, edges) for arm, model in models.items()})
            del models
        pieces.append(read_scores(path, arms, cohort).assign(seed=seed))
        if archive_path:
            pieces.append(read_scores(archive_path, ("f43_full",), cohort).assign(seed=seed))
    return pd.concat(pieces, ignore_index=True)


def publish_row(row, frame):
    cells = []
    summarize_cells(frame, "backbone", row, cells)
    path = DEST / "tables"
    path.mkdir(parents=True, exist_ok=True)
    atomic_csv(path / f"row{row}_metrics.csv", arm_metric_summary(pd.DataFrame(cells)))
    effects = []
    cache = {}
    family_size = len(ROWS) * len(CONTRASTS) * len(CONDITIONS) * 2
    for i, j in CONTRASTS:
        label = f"{DISPLAY[i]} − {DISPLAY[j]}"
        contrast = comparison("A2", label, ARMS[i], ARMS[j], ROWS)
        for metric in ("top1", "bbe_norm"):
            cells = paired_delta(frame, contrast, metric, cache)
            for condition, group in cells.groupby("condition", sort=False):
                effects.append({
                    "row": row, "contrast": label, "condition": condition, "metric": metric,
                    **bootstrap_paired(group, family_size),
                })
    atomic_csv(path / f"row{row}_effects.csv", pd.DataFrame(effects))


def publish():
    path = DEST / "tables"
    preceding = pd.read_csv(PAPER / "arm_metrics.csv", dtype={"condition": str})
    tables = [preceding.loc[(preceding.scope == "backbone")
                            & preceding.row.isin(MECHANISM_ROWS) & preceding.arm.isin(ARMS)]]
    completed = []
    for row in ROWS:
        metric_path = path / f"row{row}_metrics.csv"
        if metric_path.exists() and (path / f"row{row}_effects.csv").exists():
            tables.append(pd.read_csv(metric_path, dtype={"condition": str}))
            completed.append(row)
    metrics = pd.concat(tables, ignore_index=True)
    values = metrics.set_index(["row", "condition", "arm"], verify_integrity=True).top1_mean
    atomic_csv(DEST / "arm_metrics.csv", metrics)
    lines = [
        "# PeerGNN A2 z-score comparison",
        "",
        "Top-1 is the mean of three checkpoints. For noisy conditions, draws are averaged within each seed.",
        "Rows 2, 6 and 9 come from the parent A2 study. Row 4/5 reuses the three row 2 backbones.",
        "Rows 3 and 8 use verified archived Linear backbones for Within-type z.",
        "",
    ]
    for condition in CONDITIONS:
        label = condition.replace("clean_full", "Full clean split").replace("clean_cohort", "Matched clean cohort")
        lines.extend((f"## {label if condition.startswith('clean') else label + ' dB'}", "",
                      "| Row | Within-type z | Global z | Without z-score |", "|---|---:|---:|---:|"))
        for row in SPLITS:
            entries = [f"{values.get((row, condition, arm)):.2%}" if (row, condition, arm) in values else "Pending"
                       for arm in ARMS]
            lines.append(f"| {'4/5' if row == 4 else row} | {' | '.join(entries)} |")
        lines.append("")
    (DEST / "report.md").write_text("\n".join(lines), encoding="utf-8")
    atomic_json(DEST / "report_status.json", {
        "complete": set(completed) == set(ROWS), "finished_rows": sorted(completed),
        "pending_rows": sorted(set(ROWS) - set(completed)),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, choices=ROWS, default=ROWS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    paper = freeze()
    device = torch.device("cuda")
    for row in args.rows:
        if not (DEST / "tables" / f"row{row}_effects.csv").exists():
            publish_row(row, score_row(row, paper, device))
        publish()
        LOG.info("Published matched z-score comparison for row %s", row)


if __name__ == "__main__":
    main()
