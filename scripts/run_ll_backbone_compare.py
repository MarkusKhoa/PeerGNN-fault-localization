"""Compare a fixed Gaussian PeerGNN with f43 backbones on two transfers to LL."""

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
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.measurement_noise import augment_measurements
from data.paths import require_data_root
from data.splits import SplitSpec
from models.baselines.factory import build_scorer
from scripts.run_peer_study import (
    ARMS, NOISE_SEED, SOURCE, UNSEEN, build_model, score, select_positions, smoke_subset,
    verify_no_fault_duplicates,
)
from training.config import load_train_config
from training.dataset import ScenarioGraphDataset
from training.device import resolve_device
from training.experiment import load_experiment
from training.robustness import fit_robustness_calibration
from training.run import _make_batcher, _train_ggnn, setup_logger
from training.seeds import seed_everything


ARCHIVE = ROOT / "reports/peer_study/full-20261127T000536Z"
EXPERIMENTS = ROOT / "configs/experiments"
PEER = "PeerGNN"
BACKBONES = {
    "GraphSAGE f43": ("b4_chen_sage_f43", "20261112T042649Z", "20261112T042649Z"),
    "GAT f43": ("b3_chen_gat_f43", "20261112T042723Z", "20261112T042649Z"),
    "GGNN f43": ("b1_chen_ggnn_f43", "20261112T085807Z", "20261112T085807Z"),
}
FAULTS = {"SLG": 6, "LLG": 9}
SEEDS = (42, 123, 456)
COUNTS = {"EPRIckt24": (2928, 748), "DISCOp21": (590, 54)}
METRICS = ["top1", "top3", "top5", "bbe"]
GROUP = ["train_fault", "test_fault", "feeder", "noise_db", "model", "seed"]


class AugmentedBackbone(nn.Module):
    """Run the same raw-channel augmentation and batching policy as the CE PeerGNN."""

    has_training_loss = True
    pair_mode = "same"

    def __init__(self, scorer, calibration, seed):
        super().__init__()
        self.scorer = scorer
        self.calibration = calibration
        self.seed = seed
        self.generator = None

    def encode(self, features, edges):
        return self.scorer.encode(features, edges)

    def training_loss(self, features, edges, targets, feeder, criterion):
        if self.generator is None or self.generator.device != features.device:
            self.generator = torch.Generator(device=features.device).manual_seed(10_000 + self.seed)
        augmented = augment_measurements(features, self.calibration[feeder], self.generator)
        ce = criterion(self.encode(augmented, edges), targets)
        return ce, ce


def locked_backbones(seeds):
    configs = {}
    for fault, row in FAULTS.items():
        for model, (stem, slg_run, llg_run) in BACKBONES.items():
            config_stem = f"{stem}_row{row}"
            run = slg_run if fault == "SLG" else llg_run
            config_path = EXPERIMENTS / f"{config_stem}.yaml"
            spec = load_experiment(config_path)
            if spec.feature_set != "relative43":
                raise ValueError(f"Expected the f43 backbone in {config_path}")
            for seed in seeds:
                summary = ROOT / "reports/step04_train" / run / config_stem / f"seed_{seed}" / "summary.json"
                settings = json.loads(summary.read_text(encoding="utf-8"))["selected"]
                knob = "T" if model == "GGNN f43" else "graph_layers"
                if set(settings) != {knob, "lr"} or settings["lr"] != 0.001:
                    raise ValueError(f"Unexpected validation settings in {summary}")
                configs[fault, model, seed] = (spec, settings, summary)
    return configs


def load_locations(seed):
    path = ARCHIVE / f"primary_locations_{seed}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if set(raw) != set(SOURCE):
        raise ValueError(f"Unexpected source feeders in {path}")
    parts = {feeder: tuple(set(splits[name]) for name in ("fit", "validation", "test"))
             for feeder, splits in raw.items()}
    for feeder, (fit, validation, test) in parts.items():
        if not fit or not validation or not test or fit & validation or fit & test or validation & test:
            raise ValueError(f"Invalid location partition in {feeder} for seed {seed}")
    return parts


def partition(data, locations, fault, smoke):
    subsets = []
    assigned = 0
    for part in range(3):
        positions = select_positions(data, locations, part, (fault,))
        assigned += len(positions)
        if part < 2:
            subset = data.subset(positions)
            subsets.append(smoke_subset(subset, 64 if part == 0 else 24) if smoke else subset)
    if assigned != len(data):
        raise ValueError(f"Some {fault} scenarios are missing from the locked split")
    return tuple(subsets)


def checkpoint_path(out, fault, model, seed):
    filename = f"{fault.lower()}_{model.lower().replace(' ', '_')}_{seed}.pt"
    if fault == "SLG" and model == PEER:
        return ARCHIVE / f"primary_ce_{seed}.pt"
    return out / "checkpoints" / filename


def model_for(peer_spec, configs, fault, model, seed, calibration):
    if model == PEER:
        return build_model(peer_spec, ARMS["primary"]["ce"], calibration, seed)
    spec, params, _ = configs[fault, model, seed]
    seed_everything(seed)
    return AugmentedBackbone(build_scorer(spec, seed=seed, overrides=params), calibration, seed)


def restore_model(path, peer_spec, configs, fault, name, seed, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = model_for(peer_spec, configs, fault, name, seed, saved["calibration"])
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


def train_source(data, fault, out, config, peer_spec, settings, seeds, smoke, device, logger):
    for seed in seeds:
        fit, val = partition(data, load_locations(seed), fault, smoke)
        calibration = fit_robustness_calibration(fit, seed=seed, deadband=False)["noise_rms"]
        if fault == "SLG" and not smoke:
            saved = torch.load(checkpoint_path(out, fault, PEER, seed), map_location="cpu", weights_only=True)
            for feeder in SOURCE:
                np.testing.assert_allclose(calibration[feeder], saved["calibration"][feeder], rtol=1e-10)
        for name in (PEER, *BACKBONES):
            path = checkpoint_path(out, fault, name, seed)
            if path.is_file():
                logger.info("Reuse %s %s seed=%s", fault, name, seed)
                continue
            model = model_for(peer_spec, settings, fault, name, seed, calibration).to(device)
            seed_everything(seed)
            model, _, epochs = _train_ggnn(
                model, fit, val, learning_rate=0.001, epochs=1 if smoke else peer_spec.epochs,
                patience=peer_spec.patience, seed=seed, device=device, logger=logger,
                model_id=f"{fault}/{name}/{seed}", batcher=_make_batcher(config, peer_spec.message_steps),
            )
            tmp = path.with_suffix(".tmp")
            torch.save(dict(state=model.state_dict(), calibration=calibration, epochs=epochs), tmp)
            tmp.replace(path)
            logger.info("Completed checkpoint %s %s seed=%s epochs=%d", fault, name, seed, epochs)


def validate_types(data):
    for feeder in data.feeders():
        released = [data.feeder_cache(feeder, fault).batch.node_types for fault in ("SLG", "LLG", "LL")]
        if any(not np.array_equal(released[0], other) for other in released[1:]):
            raise ValueError(f"Fault files disagree on node type or ordering for {feeder}")


def eval_conditions(data, smoke):
    result = {}
    for fault in (*FAULTS, "LL"):
        subset = data.subset(select_positions(data, None, 2, (fault,)))
        if smoke:
            subset = smoke_subset(subset, 32)
        result[fault] = subset
    if not smoke:
        for feeder, (expected_events, expected_locations) in COUNTS.items():
            targets = {fault: set(data.feeder_cache(feeder, fault).batch.targets) for fault in result}
            if (data.feeder_cache(feeder, "LL").batch.n_scenarios != expected_events
                    or len(targets["LL"] & targets["LLG"] & targets["SLG"]) != expected_locations
                    or len(targets["LL"]) != expected_locations):
                raise ValueError(f"Unexpected held-out LL cohort for {feeder}")
    return result


def score_checkpoint(out, fault, name, seed, subsets, reference, config, peer_spec, settings, smoke, device, logger):
    path = checkpoint_path(out, fault, name, seed)
    csv = out / "scoring" / f"{fault.lower()}_{name.lower().replace(' ', '_')}_{seed}.csv"
    if csv.is_file():
        return pd.read_csv(csv, dtype={"noise_db": str})
    model = restore_model(path, peer_spec, settings, fault, name, seed, device)
    params = {} if name == PEER else settings[fault, name, seed][1]
    batch_steps = params.get("T", params.get("graph_layers", peer_spec.message_steps))
    rows = []
    for test_fault in (fault, "LL"):
        for noise in (None, 40) if smoke else (None, 40, 30):
            logger.info("Scoring %s/%s/%s on %s at %s dB", fault, name, seed, test_fault, noise)
            events, _ = score(
                model, subsets[test_fault], config, device, noise_db=noise, calibration=reference,
                smoke=False, split="unseen", batch_steps=batch_steps,
            )
            rows.extend({
                key: event[key] for key in ("feeder", "scenario", "target", "predicted", "noise_db", *METRICS)
            } | {"train_fault": fault, "test_fault": test_fault, "model": name, "seed": seed} for event in events)
    frame = pd.DataFrame(rows)
    tmp = csv.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(csv)
    return frame


def validate_scores(events, subsets, seeds, conditions):
    expected_runs = {
        (fault, name, seed) for fault in FAULTS for name in (PEER, *BACKBONES) for seed in seeds
    }
    actual_runs = set(events[["train_fault", "model", "seed"]].itertuples(index=False, name=None))
    if actual_runs != expected_runs:
        raise ValueError("Incomplete set of scored checkpoints")
    keys = GROUP + ["scenario"]
    if events.duplicated(keys).any():
        raise ValueError("Duplicate event in result shards")
    expected_events = {}
    for fault, subset in subsets.items():
        expected_events[fault] = {
            (feeder, local, int(subset.feeder_cache(feeder, fault).batch.targets[local]))
            for feeder, _, local in (subset.record(i) for i in range(len(subset)))
        }
    identity = ["feeder", "scenario", "target"]
    for (fault, name, seed), run in events.groupby(["train_fault", "model", "seed"]):
        for evaluated in (fault, "LL"):
            cohorts = run[run.test_fault == evaluated].groupby("noise_db")
            if set(cohorts.groups) != set(conditions):
                raise ValueError(f"Incomplete evaluation for {fault}/{name}/{seed} on {evaluated}")
            for noise, cohort in cohorts:
                if set(cohort[identity].itertuples(index=False, name=None)) != expected_events[evaluated]:
                    raise ValueError(f"Wrong evaluation cohort for {fault}/{name}/{seed} on {evaluated}/{noise}")


def verify_archived_scores(events, out, smoke):
    fresh = events[(events.train_fault == "SLG") & (events.model == PEER)]
    key = ["seed", "feeder", "test_fault", "noise_db"]
    measured = fresh.groupby(key).top1.agg(["mean", "size"]).reset_index()
    if smoke:
        event_key = key + ["scenario"]
        columns = ["seed", "feeder", "fault", "noise_db", "scenario", "top1", "study", "arm", "split"]
        previous = pd.read_csv(ARCHIVE / "per_event.csv", usecols=columns, dtype={"noise_db": str})
        previous = previous[(previous.study == "primary") & (previous.arm == "ce") & (previous.split == "unseen")]
        previous = previous.rename(columns={"fault": "test_fault"})
        matched = fresh[event_key].merge(previous[event_key + ["top1"]], on=event_key, validate="one_to_one")
        prior = matched.groupby(key).top1.agg(archived_top1="mean", count="size").reset_index()
    else:
        previous = pd.read_csv(ARCHIVE / "metrics.csv", dtype={"noise_db": str})
        previous = previous[(previous.study == "primary") & (previous.arm == "ce") &
                            (previous.split == "unseen") & (previous.scope == "all_events")]
        previous = previous.rename(columns={"fault": "test_fault", "top1": "archived_top1"})
        prior = previous[key + ["archived_top1", "count"]]
    checks = measured.merge(prior, on=key, validate="one_to_one").rename(
        columns={"mean": "rescored_top1", "size": "rescored_count", "count": "archived_count"}
    )
    checks["delta_top1"] = checks.rescored_top1 - checks.archived_top1
    checks.to_csv(out / "archive_reproduction.csv", index=False)
    if len(checks) != len(prior) or len(checks) != len(measured) or not checks.rescored_count.eq(checks.archived_count).all():
        raise ValueError("Archived PeerGNN evaluation cohorts changed")
    if not checks.delta_top1.abs().le(1e-8).all():
        raise ValueError("Archived PeerGNN predictions did not reproduce the saved Top-1")


def summarize(events, out, smoke):
    per_event = events.groupby(GROUP)[METRICS].agg("mean").reset_index().assign(scope="all_events")
    nodes = events.groupby(GROUP + ["target"])[METRICS].agg("mean").reset_index()
    node_sets = nodes.groupby(["train_fault", "feeder", "target"]).test_fault.transform("nunique")
    shared = nodes[node_sets == 2]
    per_node = shared.groupby(GROUP)[METRICS].agg("mean").reset_index().assign(scope="common_locations")
    by_seed = pd.concat([per_event, per_node], ignore_index=True)
    by_seed.to_csv(out / "metrics_by_seed.csv", index=False)
    source = per_node[per_node.test_fault == per_node.train_fault]
    target = per_node[per_node.test_fault == "LL"]
    transfer_key = [key for key in GROUP if key != "test_fault"]
    gap = target.set_index(transfer_key)[METRICS] - source.set_index(transfer_key)[METRICS]
    gap.reset_index().to_csv(out / "transfer_gap_by_seed.csv", index=False)
    summary = by_seed.groupby([key for key in GROUP if key != "seed"] + ["scope"])[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    transfers = shared[shared.test_fault == "LL"]
    rng = np.random.default_rng(2026)
    comparisons = []
    for (fault, feeder, noise), cohort in transfers.groupby(["train_fault", "feeder", "noise_db"]):
        pivot = cohort.pivot(index=["seed", "target"], columns="model", values=METRICS)
        if pivot.isna().any().any():
            raise ValueError("Paired bootstrap requires matching model, seed and location")
        reference = pivot.xs(PEER, axis=1, level="model")
        for baseline in BACKBONES:
            delta = reference - pivot.xs(baseline, axis=1, level="model")
            by_location = delta.groupby("target").mean()
            if not smoke and len(by_location) != COUNTS[feeder][1]:
                raise ValueError(f"Incomplete paired cohort for {fault} to LL on {feeder}")
            draws = rng.integers(len(by_location), size=(2000, len(by_location)))
            estimates = by_location.to_numpy()[draws].mean(1)
            bounds = np.quantile(estimates, (0.025, 0.975), axis=0)
            for index, metric in enumerate(METRICS):
                comparisons.append(dict(
                    train_fault=fault, feeder=feeder, noise_db=noise, baseline=baseline, metric=metric,
                    peer_minus_baseline=by_location[metric].mean(), ci95_low=bounds[0, index],
                    ci95_high=bounds[1, index], locations=len(by_location),
                ))
    paired = pd.DataFrame(comparisons)
    paired.to_csv(out / "paired_deltas.csv", index=False)
    return summary.reset_index(), paired


def write_report(out, summary, paired, smoke):
    title = "# PeerGNN vs. f43 backbones on transfers to LL"
    lines = [title, "", "Smoke run." if smoke else
             "Three seeds per model. LL was held out of training and checkpoint selection.", "",
             "Primary endpoint uses clean LL and equal weight per common fault location. "
             "EPRIckt24 is the primary feeder. DISCOp21 is reported separately.", ""]
    subset = summary[(summary.test_fault == "LL") & (summary.noise_db == "clean") &
                     (summary.scope == "common_locations")]
    for (fault, feeder), group in subset.groupby(["train_fault", "feeder"]):
        lines.extend([
            f"## {fault} → LL on {feeder}", "",
            "| Model | Top-1 | Top-3 | Top-5 | BBE (hops) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for row in group.sort_values(["top1_mean", "model"], ascending=[False, True]).itertuples():
            rates = []
            for metric in METRICS[:3]:
                rate = f"{100 * getattr(row, f'{metric}_mean'):.2f}%"
                if not smoke:
                    rate += f" ± {100 * getattr(row, f'{metric}_std'):.2f}"
                rates.append(rate)
            bbe = f"{row.bbe_mean:.2f}" + ("" if smoke else f" ± {row.bbe_std:.2f}")
            lines.append(f"| {row.model} | {' | '.join(rates)} | {bbe} |")
        lines.append("")
        deltas = paired[(paired.train_fault == fault) & (paired.feeder == feeder) &
                        (paired.noise_db == "clean") & (paired.metric == "top1")]
        for row in deltas.itertuples():
            lines.append(
                f"- PeerGNN vs. {row.baseline} {100 * row.peer_minus_baseline:+.2f} percentage points "
                f"(95% location bootstrap {100 * row.ci95_low:+.2f} to {100 * row.ci95_high:+.2f})."
            )
        lines.append("")
    lines.extend([
        "## Evidence", "", "- [Summary by condition](summary.csv)", "- [Results by seed](metrics_by_seed.csv)",
        "- [Paired deltas and intervals](paired_deltas.csv)", "- [Same-type to LL gap](transfer_gap_by_seed.csv)",
        "- [Event-level results](per_event.csv)", "- [Archived PeerGNN reproduction](archive_reproduction.csv)",
        "- [Locked configuration](manifest.json)", "- [Run log](run.log)", "",
        "The LL cohort was previously scored with PeerGNN. This is a matched follow-up comparison. "
        "The release's original min-max scaling is used as provided.", "",
    ])
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.out or ROOT / "reports" / "ll_backbone_compare" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for directory in (out, out / "checkpoints", out / "scoring"):
        directory.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out / "run.log")
    spec = load_experiment(EXPERIMENTS / "contrast_gnn_robust_hard_aug.yaml")
    config = load_train_config(ROOT / "configs/train.yaml", repo_root=ROOT)
    protocol = yaml.safe_load(config.protocol_path.read_text(encoding="utf-8"))
    data_root = require_data_root(ROOT, protocol["data"]["extracted_candidates"])
    device = resolve_device(args.device)
    seeds = (42,) if args.smoke else SEEDS
    test_feeders = UNSEEN[1:] if args.smoke else UNSEEN
    settings = locked_backbones(seeds)
    references = {}
    for seed in seeds:
        archived = torch.load(checkpoint_path(out, "SLG", PEER, seed), map_location="cpu", weights_only=True)
        references[seed] = np.median(list(archived["calibration"].values()), axis=0).tolist()
    manifest = dict(
        smoke=args.smoke, seeds=seeds, source=SOURCE, unseen=test_feeders,
        device=str(device), peer_config=spec.source_path.read_text(encoding="utf-8"),
        eval_noise_seed=NOISE_SEED, eval_noise_rms_by_seed=references,
        archive=str(ARCHIVE.relative_to(ROOT)),
        archived_weights_sha256={
            seed: sha256(checkpoint_path(out, "SLG", PEER, seed).read_bytes()).hexdigest() for seed in seeds
        },
        location_sha256={seed: sha256((ARCHIVE / f"primary_locations_{seed}.json").read_bytes()).hexdigest()
                         for seed in seeds},
        configurations=[
            dict(train_fault=fault, model=name, seed=seed, settings=params, selection=str(selection.relative_to(ROOT)),
                 config=backbone.source_path.read_text(encoding="utf-8"))
            for (fault, name, seed), (backbone, params, selection) in settings.items()
        ],
    )
    payload = json.dumps(manifest, indent=2)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file() and manifest_path.read_text(encoding="utf-8") != payload:
        raise ValueError("Output already contains a different study manifest")
    manifest_path.write_text(payload, encoding="utf-8")

    # Open held-out data only after all training checkpoints have been frozen.
    for fault in FAULTS:
        train_data = ScenarioGraphDataset(data_root, SplitSpec(fault, SOURCE, UNSEEN, (fault,)), role="train")
        train_source(train_data, fault, out, config, spec, settings, seeds, args.smoke, device, logger)
        del train_data
    if not args.smoke:
        audit = ScenarioGraphDataset(data_root, SplitSpec("audit", SOURCE, UNSEEN, (*FAULTS, "LL")), role="train")
        validate_types(audit)
        development = audit.subset(select_positions(audit, None, 0, tuple(FAULTS)))
        verify_no_fault_duplicates(development, audit, "LL")
        del development, audit
        logger.info("Source and held-out LL input audit passed")

    test_split = SplitSpec("held-out", SOURCE, test_feeders, tuple(FAULTS), test_fault_types=(*FAULTS, "LL"))
    test = ScenarioGraphDataset(data_root, test_split, role="test")
    validate_types(test)
    subsets = eval_conditions(test, args.smoke)
    conditions = ("clean", "40") if args.smoke else ("clean", "40", "30")
    frames = [
        score_checkpoint(out, "SLG", PEER, seed, subsets, references[seed], config, spec, settings,
                         args.smoke, device, logger)
        for seed in seeds
    ]
    verify_archived_scores(pd.concat(frames, ignore_index=True), out, args.smoke)
    logger.info("Archived PeerGNN SLG scores verified%s", " on smoke cohorts" if args.smoke else "")
    frames.extend(
        score_checkpoint(out, fault, model, seed, subsets, references[seed], config, spec, settings,
                         args.smoke, device, logger)
        for fault in FAULTS for model in (PEER, *BACKBONES) for seed in seeds
        if (fault, model) != ("SLG", PEER)
    )
    events = pd.concat(frames, ignore_index=True)
    validate_scores(events, subsets, seeds, conditions)
    events.to_csv(out / "per_event.csv", index=False)
    summary, paired = summarize(events, out, args.smoke)
    write_report(out, summary, paired, args.smoke)
    logger.info("Completed LL backbone comparison in %s", out.resolve())


if __name__ == "__main__":
    main()
