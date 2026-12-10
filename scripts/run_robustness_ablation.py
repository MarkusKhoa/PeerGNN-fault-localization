#!/usr/bin/env python3
"""Train the four PeerGNN robustness variants and run paired evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.splits import split_spec_by_name  # noqa: E402
from eval.inference_study import run_inference_study  # noqa: E402
from eval.rescore import load_test_dataset  # noqa: E402
from training.experiment import load_experiment  # noqa: E402
from training.robustness import VARIANTS  # noqa: E402
from training.run import run_one_experiment, setup_logger, write_experiment_child  # noqa: E402


def snapshot_configs(workspace: Path, training: Path, *, smoke: bool) -> list[Path]:
    snapshots = training / "configs"
    snapshots.mkdir(parents=True, exist_ok=True)
    paths = []
    for stem in VARIANTS:
        source = workspace / "configs" / "experiments" / f"{stem}.yaml"
        contents = source.read_bytes()
        if smoke:
            payload = yaml.safe_load(contents)
            payload.update(epochs=1, seeds=[42], patience=0)
            contents = yaml.safe_dump(payload, sort_keys=False).encode("utf-8")
        destination = snapshots / source.name
        if not destination.exists():
            # The snapshots are private to this run and serve as its checkpoint loader inputs.
            destination.write_bytes(contents)
        elif destination.read_bytes() != contents:
            raise ValueError(f"Existing study configuration differs from {source} for {destination}")
        paths.append(destination)
    return paths


def train_variants(workspace: Path, out: Path, *, smoke: bool) -> Path:
    training = out / "training"
    specs = [load_experiment(path) for path in snapshot_configs(workspace, training, smoke=smoke)]
    logger = setup_logger(training / "train.log")
    logger.propagate = False
    manifest_path = training / "manifest.json"
    manifest = {"status": "running", "smoke": smoke, "expected_models": list(VARIANTS), "seeds": list(specs[0].seeds)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    try:
        train, config = load_test_dataset(workspace, "unseen_feeder", role="train")
        test, _ = load_test_dataset(workspace, "unseen_feeder")
        split = split_spec_by_name(yaml.safe_load(config.protocol_path.read_text(encoding="utf-8")), "unseen_feeder")
        if train.feeders() & {"DISCOp21", "EPRIckt24"}:
            raise ValueError("An evaluation feeder occurs in the training pool")
        if smoke:
            indices = []
            counts: dict[str, int] = {}
            for index in range(len(train)):
                feeder = train.feeder_of(index)
                if counts.get(feeder, 0) < 24:
                    indices.append(index)
                    counts[feeder] = counts.get(feeder, 0) + 1
            train = train.subset(np.array(indices))
            test = test.subset(np.arange(8))
        for spec in specs:
            for seed in spec.seeds:
                child = training / spec.source_path.stem / f"seed_{seed}"
                if child.exists():
                    if not (child / "summary.json").is_file() or not (child / "artifacts" / f"{spec.model_id}.pt").is_file():
                        raise ValueError(f"Incomplete checkpoint at {child}")
                    logger.info("Reusing %s / seed %d", spec.source_path.stem, seed)
                    continue
                logger.info("Training %s / seed %d", spec.source_path.stem, seed)
                result, scorer = run_one_experiment(config, spec, split, logger, seed=seed, train_data=train, eval_data=test)
                staged = child.with_name(f".{child.name}-{uuid4().hex}")
                write_experiment_child(staged, spec, result, scorer, run_id=out.name)
                staged.rename(child)
                del scorer
                logger.info("Completed %s / seed %d", spec.source_path.stem, seed)
    except BaseException:
        manifest["status"] = "failed"
        raise
    else:
        manifest["status"] = "complete"
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return training


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run one epoch at seed 42 on a small subset.")
    parser.add_argument("--train-only", action="store_true", help="Leave evaluation to run_inference_study.py.")
    parser.add_argument("--out", type=Path, help="Study directory. An existing run reuses completed checkpoints.")
    args = parser.parse_args()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (args.out or REPO_ROOT / "reports" / "robustness_ablation" / run_id).resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    training = train_variants(REPO_ROOT, out, smoke=args.smoke)
    if not args.train_only:
        evaluation = out / "evaluation"
        while evaluation.exists():
            manifest = evaluation / "manifest.json"
            if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8"))["status"] == "complete":
                break
            evaluation = out / f"evaluation-{uuid4().hex[:8]}"
        else:
            run_inference_study(REPO_ROOT, evaluation, mode="all", smoke=args.smoke, robustness_run=training)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
