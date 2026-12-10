"""Refit clean-only PeerGNN controls for absolute depth and edge attributes."""

from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_paper_noise import METRICS, ROOT, SPLITS, load_test_dataset
from run_peer_ablation import MatchedBatcher, apply_arm, cohort_path, reference_descriptor, seed_ids, sha256, source_view
from peer_ablation_eval import Hub, SEEDS, atomic_csv, atomic_json, event_frame, score_summary
from models.baselines.factory import build_scorer
from models.proposed.sweep_gnn import DEPTH_ENC_DIM
from training.experiment import load_experiment
from training.run import _snapshot_state, _train_ggnn
from training.seeds import seed_everything


LOG = logging.getLogger("peer_clean_topology")
ARMS = ("no_depth", "absolute_depth", "direction_only", "adjacency_only")
POOL_ROWS = {2: (2, 4, 6), 3: (3,), 7: (7,), 8: (8,), 9: (9,)}


def clean_recipe(pool, seed):
    source = reference_descriptor(pool, seed)["periodic_clean"]
    weights = ROOT / source["weights"]
    if sha256(weights) != source["sha256"]:
        raise ValueError(f"Periodic Clean checkpoint changed: {weights}")
    if source["summary"] is None:
        selected = torch.load(weights, map_location="cpu", weights_only=True)["selected"]
    else:
        selected = json.loads((ROOT / source["summary"]).read_text(encoding="utf-8"))["selected"]
    spec = replace(load_experiment(ROOT / source["config"]), split=SPLITS[pool], grid=None)
    if spec.use_depth or spec.numeric_embedding != "periodic" or spec.noise_augment or spec.scale_augment:
        raise ValueError(f"Expected a clean, no-depth periodic recipe: {spec.source_path}")
    return spec, selected, source


def make_arm(spec, selected, seed, arm):
    seed_everything(seed)
    model = build_scorer(spec, seed=seed, overrides=selected)
    if arm == "absolute_depth":
        # Add this projection after initializing the shared modules so paired arms
        # start with the same encoder, attention, pooling, and readout weights.
        model.use_depth = True
        model.depth_proj = torch.nn.Linear(DEPTH_ENC_DIM, model.hidden_dim)
    else:
        edges = {"no_depth": "full", "direction_only": "direction", "adjacency_only": "adjacency"}[arm]
        apply_arm(model, node="full", edges=edges)
    # The extra initialization must not advance dropout's training RNG.
    seed_everything(seed)
    return model


def fit_arm(out, pool, seed, arm, spec, selected, fit, val, config, device):
    path = out / "fits" / str(pool) / f"{arm}_{seed}.pt"
    model = make_arm(spec, selected, seed, arm).to(device)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != [pool, seed, arm]:
            raise ValueError(f"Checkpoint identity changed: {path}")
        model.load_state_dict(saved["weights"])
        return model.eval()
    steps = int(selected.get("message_steps", spec.message_steps))
    batcher = MatchedBatcher(config.batch_size_scenarios, config.node_slot_budget, steps,
                            config.eval_batch_multiplier)
    LOG.info("Fit clean pool %s · %s · seed %s", pool, arm, seed)
    model, _, epochs = _train_ggnn(
        model, fit, val, learning_rate=float(selected.get("lr", spec.learning_rate)), epochs=spec.epochs,
        patience=spec.patience, seed=seed, device=device, logger=LOG, model_id=arm, batcher=batcher,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".tmp")
    torch.save({"identity": [pool, seed, arm], "weights": _snapshot_state(model), "epochs": epochs,
                "batch_sizes": batcher.snapshot()}, staging)
    staging.replace(path)
    LOG.info("Saved %s", path)
    return model.eval()


@torch.inference_mode()
def score_row(hub, model, arm, path):
    width = min(128, max(1, 360_000 // hub.cache.batch.n_nodes))
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".tmp")
    with gzip.open(staging, "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
        offset = 0
        while offset < len(hub.full_ids):
            ids = hub.full_ids[offset:offset + width]
            try:
                _, x, edges = hub.input_batch(ids, None, 0)
                frame = event_frame(hub, ids, {arm: model.encode(x, edges)}, "clean_full", 0)
            except torch.cuda.OutOfMemoryError:
                if width == 1:
                    raise
                x = None
                width = max(1, width // 2)
                torch.cuda.empty_cache()
                continue
            frame.to_csv(stream, index=False, header=offset == 0)
            offset += len(ids)
    staging.replace(path)
    LOG.info("Scored %s", path)


def summarize(out):
    rows = []
    for path in sorted((out / "events").glob("*/*.csv.gz")):
        name, seed = path.name.removesuffix(".csv.gz").rsplit("_", 1)
        row = int(path.parent.name)
        events = pd.read_csv(path)
        n = json.loads(cohort_path(row).read_text(encoding="utf-8"))["n_full"]
        if set(events.arm) != {name} or not np.array_equal(events.scenario, np.arange(n)):
            raise ValueError(f"Incomplete clean case roster: {path}")
        rows.append({"row": row, "seed": int(seed), "arm": name, **score_summary(events)})
    if not rows:
        return
    by_seed = pd.DataFrame(rows).drop(columns="denoised_fraction")
    atomic_csv(out / "by_seed.csv", by_seed)
    complete = by_seed.groupby("row").size()
    finished = by_seed[by_seed.row.isin(complete[complete == len(ARMS) * len(SEEDS)].index)]
    if not finished.empty:
        grouped = finished.groupby(["row", "arm"])
        means = grouped[list(METRICS)].mean().join(grouped["top1"].std().rename("top1_sd")).reset_index()
        reference = means[means.arm == "no_depth"].set_index("row").top1
        means["delta_top1_pp"] = 100 * (means.top1 - means.row.map(reference))
        atomic_csv(out / "clean_comparison.csv", means)


def run(out, pools, device, smoke, resume_report_repair=None):
    recipes = {(pool, seed): clean_recipe(pool, seed) for pool in POOL_ROWS for seed in SEEDS}
    manifest = {"mode": "clean fit and clean test", "arms": list(ARMS), "seeds": list(SEEDS),
                "pool_rows": POOL_ROWS, "script_sha256": sha256(Path(__file__)),
                "recipes": {f"{p}/{s}": {"checkpoint": ref, "selected": selected}
                            for (p, s), (_, selected, ref) in recipes.items()}}
    path = out / "manifest.json"
    if path.exists():
        frozen = json.loads(path.read_text(encoding="utf-8"))
        expected = json.loads(json.dumps(manifest))
        if resume_report_repair is not None:
            if frozen["script_sha256"] != resume_report_repair:
                raise ValueError("Report repair must name the frozen original script hash")
            expected["script_sha256"] = resume_report_repair
        if frozen != expected:
            raise ValueError(f"Clean study inputs changed: {path}")
        if resume_report_repair is not None:
            atomic_json(out / "report_repair.json", {"original_sha256": resume_report_repair,
                        "reporting_script_sha256": manifest["script_sha256"]})
    else:
        atomic_json(path, manifest)
    if not smoke:
        summarize(out)
    for pool in pools:
        train, config = load_test_dataset(ROOT, SPLITS[pool], role="train")
        seeds = SEEDS[:1] if smoke else SEEDS
        if smoke:
            train = train.subset(np.arange(min(96, len(train))))
        models = {}
        for seed in seeds:
            spec, selected, _ = recipes[pool, seed]
            if smoke:
                spec = replace(spec, epochs=1)
            fit, val = source_view(train, spec, seed)
            atomic_json(out / "partitions" / f"{pool}_{seed}.json",
                        {"fit": seed_ids(fit), "validation": seed_ids(val)})
            for arm in ARMS:
                models[arm, seed] = fit_arm(out, pool, seed, arm, spec, selected, fit, val, config, device).cpu()
        del train, fit, val
        for row in POOL_ROWS[pool][:1] if smoke else POOL_ROWS[pool]:
            hub = Hub(row, cohort_path(row), device)
            if smoke:
                hub.full_ids = hub.full_ids[:16]
            for (arm, seed), model in models.items():
                scores = out / "events" / str(row) / f"{arm}_{seed}.csv.gz"
                if not scores.exists():
                    score_row(hub, model.to(device), arm, scores)
                    model.cpu()
            del hub
        if not smoke:
            summarize(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pools", nargs="+", type=int, choices=tuple(POOL_ROWS), default=(7, 8, 9, 2, 3))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume-report-repair", metavar="FROZEN_SHA256",
                        help="Resume existing fits after a verified reporting-only script change")
    flags = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run(flags.out / "smoke" if flags.smoke else flags.out, flags.pools, torch.device(flags.device), flags.smoke,
        flags.resume_report_repair)


if __name__ == "__main__":
    main()
