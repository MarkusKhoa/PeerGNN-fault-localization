"""Run the locked PeerGNN Gaussian fault-transfer and sparse-meter comparisons."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import blake2b
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.measurement_noise import add_measurement_noise, gaussian_noise
from data.paths import require_data_root
from data.splits import SplitSpec
from models.proposed.peer_study import PeerStudyGnn, meter_layout
from training.batching import feeder_chunks, stack_same_feeder
from training.config import load_train_config
from training.dataset import ScenarioGraphDataset
from training.device import resolve_device
from training.experiment import load_experiment
from training.robustness import fit_robustness_calibration
from training.run import _make_batcher, _train_ggnn, setup_logger
from training.seeds import seed_everything


SOURCE = ("IEEE123", "IEEE34", "EPRIckt5", "DISCOp23")
UNSEEN = ("EPRIckt24", "DISCOp21")
ARMS = {
    "primary": {"ce": ("same", 0.0, "full"), "supcon": ("same", 0.1, "full")},
    "mixed": {"ce": ("cross", 0.0, "full"), "supcon": ("cross", 0.1, "full")},
    "meters": {"pool": ("off", 0.0, "pooled"), "attention": ("off", 0.0, "attention"),
               "hop_attention": ("off", 0.0, "hops")},
}
NOISE_SEED = 2026


def partition_locations(dataset: ScenarioGraphDataset, seed: int) -> dict[str, tuple[set[int], set[int], set[int]]]:
    """Assignment derives from source SLG alone and is reused across all fault types."""
    assignments = {}
    for group, feeder in enumerate(sorted(dataset.feeders())):
        locations = np.unique(dataset.feeder_cache(feeder, "SLG").batch.targets)
        if len(locations) < 3:
            raise ValueError(f"{feeder} requires at least three SLG fault locations")
        ordered = np.random.default_rng([seed, group]).permutation(locations)
        held = max(1, round(0.10 * len(ordered)))
        assignments[feeder] = (set(ordered[2 * held :]), set(ordered[:held]), set(ordered[held : 2 * held]))
    return assignments


def select_positions(dataset, locations, part, fault_types):
    result = []
    for position in range(len(dataset)):
        feeder, fault, offset = dataset.record(position)
        if fault not in fault_types:
            continue
        target = dataset.feeder_cache(feeder, fault).batch.targets[offset]
        if locations is None or target in locations[feeder][part]:
            result.append(position)
    return np.asarray(result, dtype=np.int64)


def verify_type_alignment(dataset):
    for feeder in dataset.feeders():
        reference = dataset.feeder_cache(feeder, "SLG").batch.node_types
        for f, fault in dataset.grouped_local_indices():
            if f == feeder and not np.array_equal(reference, dataset.feeder_cache(feeder, fault).batch.node_types):
                raise ValueError(f"{feeder} {fault} has inconsistent node types across the fault files")


def verify_no_fault_duplicates(development, holdout, held_fault):
    """Compare input fingerprints across fault types at the same source feeder."""
    for (feeder, fault), indices in development.grouped_local_indices().items():
        batch = development.feeder_cache(feeder, fault).batch
        held = holdout.feeder_cache(feeder, held_fault).batch
        fingerprints = {blake2b(row, digest_size=16).digest() for row in held.features}
        if any(blake2b(batch.features[index], digest_size=16).digest() in fingerprints for index in indices):
            raise ValueError(f"{feeder} contains identical {fault} development and {held_fault} holdout inputs")


def build_model(spec, arm, calibration, seed, *, model_class=PeerStudyGnn, **model_options):
    pair_mode, weight, meters = arm
    seed_everything(seed)
    return model_class(
        in_channels=spec.in_channels, hidden_dim=spec.hidden_dim, dropout=spec.dropout,
        graph_layers=spec.graph_layers, mlp_blocks=spec.mlp_blocks, heads=spec.heads,
        numeric_embedding=spec.numeric_embedding, virtual_node=spec.virtual_node, use_depth=spec.use_depth,
        typed=spec.typed, noise_augment=True, noise_rms=calibration, noise_seed=10_000 + seed,
        pair_mode=pair_mode, supcon_weight=weight, meters=meters, **model_options,
    )


def visible_calibration(fit):
    """Estimate augmentation scale from fit and from instrumented rows only."""
    result = {}
    for (feeder, fault), indices in fit.grouped_local_indices().items():
        cache = fit.feeder_cache(feeder, fault)
        meters, _ = meter_layout(cache.batch.node_types.round().astype(int), cache.edge_index.numpy())
        observed = cache.batch.features[indices[:, None], meters[None, :], :8]
        result[feeder] = np.sqrt(np.mean(observed.astype(np.float64) ** 2, axis=(0, 1))).tolist()
    return result


def smoke_subset(data, count):
    by_group = {}
    selected = []
    for index in range(len(data)):
        feeder, fault, _ = data.record(index)
        key = feeder, fault
        seen = by_group.get(key, 0)
        if seen < count:
            selected.append(index)
            by_group[key] = seen + 1
    return data.subset(np.asarray(selected, dtype=np.int64))


@torch.inference_mode()
def score(model, dataset, config, device, *, noise_db, calibration, smoke, split, batch_steps=2):
    batcher = _make_batcher(config, batch_steps)
    batches = feeder_chunks(dataset, batcher=batcher, order=np.arange(len(dataset)), training=False)
    result = []
    elapsed = []
    hops_by_feeder = dataset.hops_by_feeder()
    for feeder, positions in batches:
        if smoke and sum(row["feeder"] == feeder for row in result) >= 32:
            continue
        features, targets, edges, _, _ = stack_same_feeder(dataset, positions, device)
        records = [dataset.record(int(i)) for i in positions]
        if noise_db is not None:
            draws = np.stack([
                gaussian_noise(
                    (1, features.shape[1], 8), seed=NOISE_SEED,
                    feeder_index=int(dataset.feeder_cache(feeder, fault).batch.feeder_index[local]),
                    start=local,
                )[0] for _, fault, local in records
            ])
            scale = features.new_tensor(calibration) * 10.0 ** (-noise_db / 20.0)
            features = add_measurement_noise(features, torch.from_numpy(draws).to(device), scale)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = perf_counter()
        logits = model.encode(features, edges)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed.append((feeder, (perf_counter() - started) * 1_000 / len(positions)))
        ranked = logits.argsort(dim=1, descending=True, stable=True)[:, :5]
        top1 = ranked[:, 0]
        top3_hits = (ranked[:, :3] == targets[:, None]).any(dim=1)
        top5_hits = (ranked == targets[:, None]).any(dim=1)
        threshold = logits.gather(1, ranked[:, -1:])
        region_size = (logits >= threshold - 1e-6).sum(1)
        ties = (logits >= logits.max(1, keepdim=True).values - 1e-6).sum(1)
        if getattr(model, "meter_mode", "full") == "full":
            unmetered = torch.zeros_like(targets, dtype=torch.bool)
        else:
            unmetered = ~model._meter_info(features, edges)["observed"][targets]
        batch_results = torch.stack(
            [targets, top1, top3_hits, top5_hits, unmetered, region_size, ties], dim=1
        ).cpu().numpy()
        hops = hops_by_feeder[feeder]
        for (_, fault, local), (target, pred, top3, top5, hidden, size, tied) in zip(
            records, batch_results, strict=True,
        ):
            result.append(dict(
                split=split, feeder=feeder, fault=fault, scenario=int(local), target=int(target), predicted=int(pred),
                top1=int(target == pred), top3=int(top3), top5=int(top5), bbe=int(hops[pred, target]),
                unmetered=bool(hidden), region_size=int(size), top_ties=int(tied),
                noise_db="clean" if noise_db is None else str(noise_db),
            ))
    return result, elapsed


def summarize(rows: pd.DataFrame, out: Path) -> None:
    group = ["study", "arm", "seed", "split", "feeder", "fault", "noise_db"]
    cols = ["top1", "top5", "bbe", "region_size", "top_ties"]
    output = []
    for scope, data in [("all_events", rows), ("unmetered", rows[rows.unmetered])]:
        if not data.empty:
            grouped = data.groupby(group)
            output.append(grouped[cols].mean().join(grouped.size().rename("count")).reset_index().assign(scope=scope))
    if not rows.empty:
        primary = rows[rows.study == "primary"]
        per_node = primary.groupby(group + ["target"])[cols].mean().reset_index()
        shared = per_node.groupby(["arm", "seed", "split", "feeder", "noise_db", "target"]).fault.transform("nunique") == 2
        common = per_node[shared]
        grouped = common.groupby(group)
        output.append(
            grouped[cols].mean().join(grouped.size().rename("count")).reset_index().assign(scope="common_locations")
        )
        report_primary(common, out)
    pd.concat(output, ignore_index=True).to_csv(out / "metrics.csv", index=False)


def report_primary(common, out):
    rows = common[(common.split == "unseen") & (common.feeder == "EPRIckt24") & (common.noise_db == "clean")]
    paired = rows.pivot(index=["seed", "target", "fault"], columns="arm", values=["top1", "bbe"]).dropna()
    if paired.empty:
        return
    changes = (paired.xs("supcon", axis=1, level="arm") - paired.xs("ce", axis=1, level="arm")).reset_index()
    ll = changes[changes.fault == "LL"]
    slg = changes[changes.fault == "SLG"]
    by_seed = ll.groupby("seed")[["top1", "bbe"]].mean()
    location_changes = ll.groupby("target").top1.mean().to_numpy()
    rng = np.random.default_rng(2026)
    bootstrap = rng.choice(location_changes, size=(2000, len(location_changes)), replace=True).mean(1)
    top1 = float(by_seed.top1.mean())
    slg_delta = float(slg.groupby("seed").top1.mean().mean())
    bbe = float(by_seed.bbe.mean())
    positive = int((by_seed.top1 > 0).sum())
    report = dict(
        locations=len(location_changes), top1_delta_percentage_points=100 * top1,
        ci95_percentage_points=(100 * np.quantile(bootstrap, [0.025, 0.975])).tolist(),
        slg_top1_delta_percentage_points=100 * slg_delta, bbe_delta_hops=bbe, seeds_increased=positive,
        meets_continuation_gate=bool(
            len(by_seed) == 3 and top1 >= 0.03 and positive >= 2 and bbe <= 0 and slg_delta >= -0.02
        ),
    )
    (out / "primary_gate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def run(study, data_root, out, config, spec, device, smoke, logger, seeds):
    sources = SOURCE[:2] if smoke else SOURCE
    unseen = UNSEEN[1:] if smoke else UNSEEN
    fit_faults = ("SLG", "LL") if study == "mixed" else ("SLG",)
    held = "LLG" if study == "mixed" else "LL"
    eval_faults = (*fit_faults, held)
    split = SplitSpec(study, sources, unseen, fit_faults, test_fault_types=eval_faults)
    source_fit = ScenarioGraphDataset(data_root, split, role="train")
    verify_type_alignment(source_fit)
    weights = {}
    for seed in seeds:
        locations = partition_locations(source_fit, seed)
        assignment = {
            feeder: {name: sorted(map(int, nodes)) for name, nodes in zip(("fit", "validation", "test"), parts)}
            for feeder, parts in locations.items()
        }
        (out / f"{study}_locations_{seed}.json").write_text(json.dumps(assignment, indent=2), encoding="utf-8")
        fit = source_fit.subset(select_positions(source_fit, locations, 0, fit_faults))
        val = source_fit.subset(select_positions(source_fit, locations, 1, fit_faults))
        if smoke:
            fit = smoke_subset(fit, 144)
            val = smoke_subset(val, 32)
        calibration = (
            visible_calibration(fit) if study == "meters"
            else fit_robustness_calibration(fit, seed=seed, deadband=False)["noise_rms"]
        )
        for name, arm in ARMS[study].items():
            checkpoint = out / f"{study}_{name}_{seed}.pt"
            if not checkpoint.exists():
                model = build_model(spec, arm, calibration, seed).to(device)
                seed_everything(seed)
                model, _, epochs = _train_ggnn(
                    model, fit, val, learning_rate=spec.learning_rate, epochs=1 if smoke else spec.epochs,
                    patience=spec.patience, seed=seed, device=device, logger=logger,
                    model_id=f"{study}/{name}/{seed}", batcher=_make_batcher(config, spec.message_steps),
                )
                payload = dict(state=model.state_dict(), calibration=calibration, epochs=epochs)
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(payload, temporary)
                temporary.replace(checkpoint)
            weights[(name, seed)] = checkpoint

    # Access target fault tensors after every arm and seed has a frozen checkpoint.
    familiar = ScenarioGraphDataset(
        data_root, SplitSpec(study, sources, unseen, eval_faults), role="train",
    )
    unseen_data = ScenarioGraphDataset(data_root, split, role="test")
    verify_type_alignment(familiar)
    verify_type_alignment(unseen_data)
    if not smoke:
        verify_no_fault_duplicates(source_fit, familiar, held)
    results = []
    timings = []
    for (name, seed), checkpoint in weights.items():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = build_model(spec, ARMS[study][name], saved["calibration"], seed).to(device)
        model.load_state_dict(saved["state"])
        model.eval()
        locations = partition_locations(source_fit, seed)
        reference = np.median(list(saved["calibration"].values()), axis=0).tolist()
        for view, data in [("familiar", familiar), ("unseen", unseen_data)]:
            for fault in eval_faults:
                indices = select_positions(data, locations if view == "familiar" else None, 2, (fault,))
                if not indices.size:
                    continue
                subset = data.subset(indices)
                for noise in ((None, 40) if smoke else (None, 40, 30)):
                    logger.info("Scoring %s/%s/%s %s %s at %s dB", study, name, seed, view, fault, noise)
                    scores, t = score(
                        model, subset, config, device, noise_db=noise, calibration=reference, smoke=smoke, split=view,
                    )
                    results.extend({**row, "study": study, "arm": name, "seed": seed} for row in scores)
                    timings.extend(dict(
                        study=study, arm=name, seed=seed, split=view, fault=fault, noise=noise, feeder=feeder,
                        inference_ms_per_event=elapsed,
                    ) for feeder, elapsed in t)
    return results, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=(*ARMS, "all"), default="primary")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "reports" / "peer_study" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out / "run.log")
    spec = load_experiment(ROOT / "configs/experiments/contrast_gnn_robust_hard_aug.yaml")
    config = load_train_config(ROOT / "configs/train.yaml", repo_root=ROOT)
    protocol = yaml.safe_load(config.protocol_path.read_text(encoding="utf-8"))
    data_root = require_data_root(ROOT, protocol["data"]["extracted_candidates"])
    device = resolve_device(args.device)
    studies = tuple(ARMS) if args.study == "all" else (args.study,)
    seeds = (42,) if args.smoke else spec.seeds
    manifest = dict(
        smoke=args.smoke, studies=studies, arms={study: ARMS[study] for study in studies}, seeds=seeds,
        source=SOURCE[:2] if args.smoke else SOURCE, unseen=UNSEEN[1:] if args.smoke else UNSEEN,
        baseline_config=spec.source_path.read_text(encoding="utf-8"),
        noise_seed=NOISE_SEED, evaluation_noise_reference="Fit-only median of per-feeder channel RMS",
        meter_root_fallback="Standard PeerGNN root node 0 when no source node is labelled (IEEE34 release)",
    )
    manifest_path = out / "manifest.json"
    content = json.dumps(manifest, indent=2)
    if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != content:
        raise ValueError("Output already contains a different study manifest")
    manifest_path.write_text(content, encoding="utf-8")
    rows = []
    timings = []
    for study in studies:
        study_rows, study_timings = run(study, data_root, out, config, spec, device, args.smoke, logger, seeds)
        rows.extend(study_rows)
        timings.extend(study_timings)
        frame = pd.DataFrame(rows)
        frame.to_csv(out / "per_event.csv", index=False)
        pd.DataFrame(timings).to_csv(out / "latency.csv", index=False)
        summarize(frame, out)
    logger.info("Completed studies in %s", out.resolve())


if __name__ == "__main__":
    main()
