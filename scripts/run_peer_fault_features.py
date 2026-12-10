"""Run matched PeerGNN fault-feature ablations on the released nine-channel benchmark."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.paths import require_data_root
from data.splits import SplitSpec
from eval.peer_fault_features_report import GROUP, METRICS, summarize
from models.proposed.peer_fault_features import PeerFaultFeaturesGnn
from scripts.run_ll_backbone_compare import ARCHIVE, COUNTS, EXPERIMENTS, SEEDS, load_locations, partition
from scripts.run_peer_study import ARMS, NOISE_SEED, SOURCE, UNSEEN, build_model, score, select_positions, smoke_subset, verify_type_alignment
from training.config import load_train_config
from training.dataset import ScenarioGraphDataset, split_train_val
from training.device import resolve_device
from training.experiment import load_experiment
from training.robustness import fit_robustness_calibration
from training.run import _make_batcher, _train_ggnn, setup_logger
from training.seeds import seed_everything


BASELINE_RUN = ROOT / "reports/ll_backbone_compare/full-20261127T024554Z"
TRANSFER_ARCHIVE = ROOT / "reports/fault_transfer/gaussian-row7-row8"
TRANSFER_BASELINE_RUN = TRANSFER_ARCHIVE / "20261127T030038Z"
TRANSFER_STEMS = {"LL": "peergnn_gaussian_row7", "LLL": "peergnn_gaussian_row8"}
LLG_COUNTS = {"EPRIckt24": 2928, "DISCOp21": 590}
PEER_ARM = ARMS["primary"]["ce"]
TRAIN_FAULTS = ("SLG", "LLG")
TEST_FAULTS = ("SLG", "LL", "LLG", "LLL")
FEATURE_ARMS = {
    "baseline": (), "local_peak": ("local_peak",), "mean": ("mean",), "depth": ("depth",),
    "mean_depth": ("mean", "depth"), "joint": ("joint",), "wide": ("wide",),
    "combined": ("local_peak", "mean", "joint", "wide"),
}
IDENTITY = ["feeder", "scenario", "target"]
NOISE = {"clean": None, "40": 40, "30": 30}


def checkpoint_path(out, fault, arm, seed):
    name = f"{fault.lower()}_{arm}_{seed}.pt"
    if arm == "baseline":
        if fault == "SLG":
            return ARCHIVE / f"primary_ce_{seed}.pt"
        if fault == "LLG":
            return BASELINE_RUN / "checkpoints" / f"llg_peergnn_{seed}.pt"
        return transfer_seed_dir(fault, seed) / "artifacts/contrast_gnn.pt"
    return out / "checkpoints" / name


def transfer_seed_dir(fault, seed):
    return TRANSFER_BASELINE_RUN / TRANSFER_STEMS[fault] / f"seed_{seed}"


def load_checkpoint(out, fault, arm, seed):
    path = checkpoint_path(out, fault, arm, seed)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if arm == "baseline" and fault in TRANSFER_STEMS:
        summary = json.loads((transfer_seed_dir(fault, seed) / "summary.json").read_text(encoding="utf-8"))
        return dict(state=saved, calibration=summary["selected"]["noise_rms"], summary=summary)
    return saved


def feature_model(spec, arm, calibration, seed, *, pair_mode=PEER_ARM[0]):
    return build_model(
        spec, (pair_mode, *PEER_ARM[1:]), calibration, seed, model_class=PeerFaultFeaturesGnn,
        fault_feature_names=FEATURE_ARMS[arm],
    )


def verify_baseline(spec, fit, saved, seed):
    feeder, fault, offset = fit.record(0)
    cache = fit.feeder_cache(feeder, fault)
    x = torch.as_tensor(cache.batch.features[offset], dtype=torch.float32)
    original = build_model(spec, PEER_ARM, saved["calibration"], seed).eval()
    disabled = feature_model(spec, "baseline", saved["calibration"], seed).eval()
    original.load_state_dict(saved["state"])
    disabled.load_state_dict(saved["state"])
    with torch.inference_mode():
        torch.testing.assert_close(original.encode(x, cache.edge_index), disabled.encode(x, cache.edge_index), rtol=0, atol=0)


def train_source(data_root, fault, out, spec, config, seeds, smoke, device, logger):
    dataset = ScenarioGraphDataset(data_root, SplitSpec(fault, SOURCE, UNSEEN, (fault,)), role="train")
    transfer = fault in TRANSFER_STEMS
    logger.info("%s source exclusions from LLG/LLL duplicate filter: %s", fault, dataset.dropped_twins)
    for seed in seeds:
        baseline = load_checkpoint(out, fault, "baseline", seed)
        if transfer:
            fit, val = split_train_val(dataset, fraction=spec.val_fraction, seed=seed,
                                       forbidden_feeders=UNSEEN, mode=spec.val_split)
            expected = baseline["summary"]
            if (len(fit), len(val)) != (expected["n_train"], expected["val_metrics"]["n_scenarios"]):
                raise ValueError(f"Archived split size changed for {fault}/{seed}")
            if smoke:
                fit, val = smoke_subset(fit, 64), smoke_subset(val, 24)
        else:
            fit, val = partition(dataset, load_locations(seed), fault, smoke)
        calibration = fit_robustness_calibration(fit, seed=seed, deadband=False)["noise_rms"]
        verify_baseline(spec, fit, baseline, seed)
        if not smoke:
            for feeder in SOURCE:
                np.testing.assert_allclose(calibration[feeder], baseline["calibration"][feeder], rtol=1e-10)
        logger.info("Verified %s baseline and split for seed=%s", fault, seed)
        for arm in FEATURE_ARMS:
            if arm == "baseline":
                continue
            checkpoint = checkpoint_path(out, fault, arm, seed)
            if checkpoint.is_file():
                logger.info("Reusing %s/%s/%s", fault, arm, seed)
                continue
            model = feature_model(spec, arm, calibration, seed, pair_mode="off" if transfer else PEER_ARM[0]).to(device)
            seed_everything(seed)
            model, loss, epochs = _train_ggnn(
                model, fit, val, learning_rate=spec.learning_rate, epochs=1 if smoke else spec.epochs,
                patience=spec.patience, seed=seed, device=device, logger=logger,
                model_id=f"{fault}/{arm}/{seed}", batcher=_make_batcher(config, spec.message_steps),
            )
            if not np.isfinite(loss) or not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError(f"Non-finite training result for {fault}/{arm}/{seed}")
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(dict(state=model.state_dict(), calibration=calibration, epochs=epochs), tmp)
            tmp.replace(checkpoint)
            logger.info("Completed checkpoint %s/%s/%s, epochs=%s", fault, arm, seed, epochs)


def evaluation_cohorts(data, smoke, *, test_faults=TEST_FAULTS):
    subsets = {}
    identities = {}
    for fault in test_faults:
        subset = data.subset(select_positions(data, None, 2, (fault,)))
        if smoke:
            subset = smoke_subset(subset, 32)
        subsets[fault] = subset
        identities[fault] = pd.DataFrame.from_records([
            (feeder, local, int(subset.feeder_cache(feeder, fault).batch.targets[local]))
            for feeder, _, local in (subset.record(i) for i in range(len(subset)))
        ], columns=IDENTITY).sort_values(IDENTITY, ignore_index=True)

    if test_faults == ("LLG",):
        for feeder, expected_events in LLG_COUNTS.items():
            if data.feeder_cache(feeder, "LLG").batch.n_scenarios != expected_events:
                raise ValueError(f"The expected LLG cohort changed for {feeder}")
        return subsets, identities, None

    common = {}
    for feeder in UNSEEN:
        slg, llg, ll = (set(data.feeder_cache(feeder, fault).batch.targets) for fault in ("SLG", "LLG", "LL"))
        common[feeder] = slg & llg & ll
        if (data.feeder_cache(feeder, "LL").batch.n_scenarios, len(common[feeder])) != COUNTS[feeder]:
            raise ValueError(f"The archived LL cohort changed for {feeder}")
    return subsets, identities, common


def score_checkpoint(out, fault, arm, seed, subsets, reference, spec, config, device, conditions, logger):
    csv = out / "scoring" / f"{fault.lower()}_{arm}_{seed}.csv"
    if csv.is_file():
        return pd.read_csv(csv, dtype={"noise_db": str})
    saved = load_checkpoint(out, fault, arm, seed)
    model = feature_model(spec, arm, saved["calibration"], seed)
    model.load_state_dict(saved["state"])
    model.to(device).eval()
    rows = []
    for test_fault, subset in subsets.items():
        for noise in conditions:
            logger.info("Scoring %s/%s/%s on %s (%s)", fault, arm, seed, test_fault, noise)
            events, _ = score(
                model, subset, config, device, noise_db=NOISE[noise], calibration=reference,
                smoke=False, split="unseen", batch_steps=spec.message_steps,
            )
            rows.extend({
                **{key: event[key] for key in (*IDENTITY, "predicted", "noise_db", *METRICS)},
                "train_fault": fault, "test_fault": test_fault, "arm": arm, "seed": seed,
            } for event in events)
    frame = pd.DataFrame(rows)
    tmp = csv.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(csv)
    return frame


def validate_shard(frame, fault, arm, seed, identities, conditions):
    if frame.empty or not (frame.train_fault.eq(fault) & frame.arm.eq(arm) & frame.seed.eq(seed)).all():
        raise ValueError(f"Invalid scoring shard for {fault}/{arm}/{seed}")
    groups = frame.groupby(["test_fault", "noise_db"])
    if set(groups.groups) != {(test, noise) for test in identities for noise in conditions}:
        raise ValueError(f"Incomplete scoring shard for {fault}/{arm}/{seed}")
    for (test_fault, _), cohort in groups:
        actual = cohort[IDENTITY].sort_values(IDENTITY, ignore_index=True)
        pd.testing.assert_frame_equal(actual, identities[test_fault])


def verify_archived_baseline(frame, fault, seed):
    if fault in TRANSFER_STEMS:
        return verify_transfer_baseline(frame, fault, seed)
    csv = BASELINE_RUN / "scoring" / f"{fault.lower()}_peergnn_{seed}.csv"
    keys = ["test_fault", "noise_db", *IDENTITY]
    archived = pd.read_csv(csv, dtype={"noise_db": str}, usecols=keys + METRICS)
    current = frame[frame.test_fault.isin((fault, "LL"))][keys + METRICS]
    paired = current.merge(archived, on=keys, suffixes=("", "_archived"), how="left", validate="one_to_one")
    checks = []
    for (test_fault, feeder, noise), cohort in paired.groupby(["test_fault", "feeder", "noise_db"]):
        for metric in METRICS:
            np.testing.assert_array_equal(cohort[metric], cohort[f"{metric}_archived"])
        checks.append(dict(train_fault=fault, test_fault=test_fault, feeder=feeder, noise_db=noise,
                           seed=seed, events=len(cohort), matching_metrics=True))
    return checks


def verify_transfer_baseline(frame, fault, seed):
    source = transfer_seed_dir(fault, seed) / "tables/per_scenario.csv"
    archived = pd.read_csv(source, usecols=["feeder", "local_index", "target", "pred", "top1", "hop_error"])
    archived = archived.rename(columns={"local_index": "scenario", "pred": "predicted", "hop_error": "bbe"})
    cohort = frame[frame.feeder.eq("EPRIckt24") & frame.noise_db.eq("clean")]
    counts = ["predicted", "top1", "bbe"]
    matched = cohort[IDENTITY + counts].merge(archived, on=IDENTITY, how="left", validate="one_to_one",
                                              suffixes=("", "_archived"))
    for metric in counts:
        np.testing.assert_array_equal(matched[metric], matched[f"{metric}_archived"])
    return [dict(train_fault=fault, test_fault="LLG", feeder="EPRIckt24", noise_db="clean",
                 seed=seed, events=len(cohort), matching_metrics=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--study", choices=("original", "to-llg"), default="original")
    args = parser.parse_args()
    transfer = args.study == "to-llg"
    train_faults = tuple(TRANSFER_STEMS) if transfer else TRAIN_FAULTS
    test_faults = ("LLG",) if transfer else TEST_FAULTS
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or ROOT / "reports/peer_fault_features" / stamp
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "scoring").mkdir(exist_ok=True)
    logger = setup_logger(out / "run.log")
    spec = load_experiment(EXPERIMENTS / "contrast_gnn_robust_hard_aug.yaml")
    specs = {fault: load_experiment(TRANSFER_ARCHIVE / "configs" / f"{TRANSFER_STEMS[fault]}.yaml")
             if transfer else spec for fault in train_faults}
    config_path = (TRANSFER_ARCHIVE if transfer else ROOT) / "configs/train.yaml"
    config = load_train_config(config_path, repo_root=ROOT)
    protocol = yaml.safe_load(config.protocol_path.read_text(encoding="utf-8"))
    data_root = require_data_root(ROOT, protocol["data"]["extracted_candidates"])
    device = resolve_device(args.device)
    seeds = (42,) if args.smoke else SEEDS
    conditions = ("clean", "40") if args.smoke else tuple(NOISE)
    references = {}
    hashes = {}
    for seed in seeds:
        path = checkpoint_path(out, "SLG", "baseline", seed)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        references[seed] = np.median(list(saved["calibration"].values()), axis=0).tolist()
        fixed_inputs = (path, checkpoint_path(out, "LLG", "baseline", seed), ARCHIVE / f"primary_locations_{seed}.json")
        if transfer:
            fixed_inputs = (path, *(file for fault in train_faults for file in (
                checkpoint_path(out, fault, "baseline", seed), transfer_seed_dir(fault, seed) / "summary.json",
            )))
        for fixed in fixed_inputs:
            hashes[fixed.relative_to(ROOT).as_posix()] = sha256(fixed.read_bytes()).hexdigest()
    manifest = dict(
        smoke=args.smoke, seeds=seeds, source=SOURCE, unseen=UNSEEN, train_faults=train_faults,
        test_faults=test_faults, arms=FEATURE_ARMS, device=str(device), noise=conditions,
        eval_noise_seed=NOISE_SEED, eval_noise_rms_by_seed=references, baseline_sha256=hashes,
        model_config=spec.source_path.read_text(encoding="utf-8"),
        training_config=config_path.read_text(encoding="utf-8"),
    )
    if transfer:
        manifest.update(study=args.study, model_config={fault: item.source_path.read_text(encoding="utf-8")
                                                      for fault, item in specs.items()},
                        training_pair_mode="off", eval_noise_reference="archived SLG training-only median")
    path = out / "manifest.json"
    content = json.dumps(manifest, indent=2)
    if path.is_file() and path.read_text(encoding="utf-8") != content:
        raise ValueError("Output already contains a different study manifest")
    path.write_text(content, encoding="utf-8")

    logger.info("Training on %s with %s seeds, smoke=%s", device, len(seeds), args.smoke)
    for fault in train_faults:
        train_source(data_root, fault, out, specs[fault], config, seeds, args.smoke, device, logger)

    split = SplitSpec("fault-features", SOURCE, UNSEEN, train_faults, test_fault_types=test_faults)
    held = ScenarioGraphDataset(data_root, split, role="test")
    if not transfer:
        verify_type_alignment(held)
    logger.info("Dropped exact LLG/LLL twins: %s", held.dropped_twins)
    subsets, identities, common = evaluation_cohorts(held, args.smoke, test_faults=test_faults)
    frames, checks = [], []
    for fault in train_faults:
        for arm in FEATURE_ARMS:
            for seed in seeds:
                frame = score_checkpoint(out, fault, arm, seed, subsets, references[seed], specs[fault], config, device, conditions, logger)
                validate_shard(frame, fault, arm, seed, identities, conditions)
                if arm == "baseline":
                    checks.extend(verify_archived_baseline(frame, fault, seed))
                frames.append(frame.astype({column: "category" for column in GROUP if column != "seed"}))
    pd.DataFrame(checks).to_csv(out / "archive_reproduction.csv", index=False)
    events = pd.concat(frames, ignore_index=True)
    del frames
    events.to_csv(out / "per_event.csv", index=False)
    backbone = ROOT / "reports/current_comparison/all_by_seed.csv" if transfer else BASELINE_RUN / "summary.csv"
    summarize(events, common, out, smoke=args.smoke, backbone_summary=backbone)
    logger.info("Completed PeerGNN fault-feature ablations in %s", out.resolve())


if __name__ == "__main__":
    main()
