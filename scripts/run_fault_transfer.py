"""Run the matched PeerGNN angle ablation and same-feeder fault-transfer controls."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.paths import require_data_root
from data.splits import split_spec_by_name
from eval.rescore import load_trained_model, rescore
from training.config import load_train_config
from training.dataset import ScenarioGraphDataset
from training.experiment import load_experiment
from training.run import run_one_experiment, setup_logger, write_experiment_child


ROWS = {6: ("SLG", "LLG"), 7: ("LL", "LLG"), 8: ("LLL", "LLG"), 9: ("LLG", "LLL")}
ARCHIVES = {7: "20261118T081106Z", 8: "20261118T163154Z"}
MODES = {"A": "full", "B": "masked", "C": "dropout30"}
SEEDS = (42, 123, 456)


def atomic_csv(frame, path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def snapshot(out, row, variant):
    original = ROOT / "configs" / "experiments" / f"contrast_gnn_nodepth_row{row}.yaml"
    config = yaml.safe_load(original.read_text())
    config.pop("grid")
    config.pop("grid_epochs")
    config.update(angle_mode=MODES[variant], rank_mode="hard", noise_augment=False,
                  protocol=f"fault_transfer_row{row}_{variant}", graph_layers=2)
    path = out / "configs" / f"row{row}_{variant}.yaml"
    payload = yaml.safe_dump(config, sort_keys=False)
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(f"Conflicting config snapshot at {path}")
    else:
        path.write_text(payload)
    return load_experiment(path)


def archive_controls(out, config, data_root, splits, logger):
    for row, archive in ARCHIVES.items():
        if all((out / "controls" / f"row{row}_{seed}.csv").is_file() for seed in SEEDS):
            continue
        source, target = ROWS[row]
        split = splits[row]
        directory = ROOT / "reports" / "step04_train" / archive
        stem = f"contrast_gnn_nodepth_row{row}"
        same_type = ScenarioGraphDataset(data_root, replace(split, test_fault_types=(source,)), role="test")
        for seed in SEEDS:
            dest = out / "controls" / f"row{row}_{seed}.csv"
            if dest.is_file():
                continue
            logger.info("Historical control row %s seed %s, scoring %s on EPRIckt24", row, seed, source)
            model = load_trained_model(directory, stem, seed, ROOT / "configs" / "experiments")
            same = pd.DataFrame(rescore(model, same_type, config))
            cross = pd.read_csv(directory / stem / f"seed_{seed}" / "tables" / "per_scenario.csv")
            if set(cross.fault_type) != {target} or abs(cross.top1.mean() - model.metrics["top1"]) > 1e-6:
                raise ValueError(f"Inconsistent historical predictions in {directory}")
            results = pd.concat([same, cross], ignore_index=True)
            atomic_csv(results.assign(row=row, seed=seed, train_fault=source, archive=archive), dest)


def train_row(out, row, variants, config, data_root, split, logger):
    train = ScenarioGraphDataset(data_root, split, role="train")
    test = ScenarioGraphDataset(data_root, split, role="test")
    for variant in variants:
        spec = snapshot(out, row, variant)
        for seed in SEEDS:
            dest = out / "training" / spec.source_path.stem / f"seed_{seed}"
            if dest.exists():
                for name in ["summary.json", "tables/per_scenario.csv", "artifacts/contrast_gnn.pt"]:
                    if not (dest / name).is_file():
                        raise ValueError(f"Incomplete checkpoint at {dest}")
                continue
            logger.info("Training row %d variant %s seed %d", row, variant, seed)
            result, scorer = run_one_experiment(config, spec, split, logger, seed=seed, train_data=train, eval_data=test)
            temp = dest.with_name(f".{dest.name}-{uuid4().hex}")
            write_experiment_child(temp, spec, result, scorer, run_id=out.name)
            temp.rename(dest)
            del scorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Resume completed checkpoints in this study directory.")
    args = parser.parse_args()
    out = (args.out or ROOT / "reports" / "fault_transfer" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")).resolve()
    for folder in ["configs", "controls", "tables"]:
        (out / folder).mkdir(parents=True, exist_ok=True)
    config = load_train_config(ROOT / "configs/train.yaml", repo_root=ROOT)
    protocol = yaml.safe_load(config.protocol_path.read_text(encoding="utf-8"))
    data_root = require_data_root(ROOT, protocol["data"]["extracted_candidates"])
    splits = {row: split_spec_by_name(protocol, f"fault_{src.lower()}_to_{dst.lower()}") for row, (src, dst) in ROWS.items()}
    logger = setup_logger(out / "run.log")
    archive_controls(out, config, data_root, splits, logger)
    for row in (7, 8):
        train_row(out, row, MODES, config, data_root, splits[row], logger)
    from eval.fault_transfer_report import main_tables, finish_report
    winner = main_tables(out)
    if winner:
        for row in (6, 9):
            train_row(out, row, ("A", winner), config, data_root, splits[row], logger)
    finish_report(out, ROOT, winner, data_root, splits)
    (out / "manifest.json").write_text(json.dumps(dict(status="complete", winner=winner, seeds=SEEDS,
        archives=ARCHIVES, feeder="EPRIckt24", rank_mode="hard", noise_augment=False), indent=2))
    logger.info("Finished %s", out)


if __name__ == "__main__":
    main()
