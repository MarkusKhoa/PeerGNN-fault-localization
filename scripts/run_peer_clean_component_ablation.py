"""Refit pooling and FiLM controls and combine them with clean topology ablations."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from run_peer_ablation import MatchedBatcher, apply_arm, cohort_path, seed_ids, sha256, source_view
from run_peer_clean_topology_ablation import POOL_ROWS, clean_recipe, make_arm, score_row
from run_paper_noise import METRICS, ROOT, SPLITS, load_test_dataset
from peer_ablation_eval import Hub, SEEDS, atomic_csv, atomic_json, bootstrap_paired, score_summary
from training.run import _snapshot_state, _train_ggnn


LOG = logging.getLogger("peer_clean_components")
COMPONENTS = {
    "no_pooling": {"pooling": False, "film": True},
    "no_film": {"pooling": True, "film": False},
}
CONTRASTS = (
    ("absolute_depth", "absolute_depth", "no_depth"),
    ("electrical_edge_features", "no_depth", "direction_only"),
    ("bfs_edge_direction", "direction_only", "adjacency_only"),
    ("feeder_pooling", "no_depth", "no_pooling"),
    ("device_type_film", "no_depth", "no_film"),
)
ARM_NAMES = tuple(sorted({arm for _, with_component, without_component in CONTRASTS
                          for arm in (with_component, without_component)}))


def component_model(spec, selected, seed, arm):
    model = make_arm(spec, selected, seed, "no_depth")
    return apply_arm(model, node="full", edges="full", **COMPONENTS[arm])


def fit_component(out, pool, seed, arm, spec, selected, fit, val, config, device):
    path = out / "fits" / str(pool) / f"{arm}_{seed}.pt"
    model = component_model(spec, selected, seed, arm).to(device)
    identity = [pool, seed, arm]
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"Unexpected checkpoint identity in {path}")
        model.load_state_dict(saved["weights"])
        return model.eval()
    steps = int(selected.get("message_steps", spec.message_steps))
    batcher = MatchedBatcher(config.batch_size_scenarios, config.node_slot_budget, steps,
                            config.eval_batch_multiplier)
    LOG.info("Fit clean pool %s %s seed %s", pool, arm, seed)
    model, _, epochs = _train_ggnn(
        model, fit, val, learning_rate=float(selected.get("lr", spec.learning_rate)), epochs=spec.epochs,
        patience=spec.patience, seed=seed, device=device, logger=LOG, model_id=arm, batcher=batcher,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".tmp")
    torch.save({"identity": identity, "weights": _snapshot_state(model), "epochs": epochs,
                "batch_sizes": batcher.snapshot()}, staged)
    staged.replace(path)
    LOG.info("Saved %s", path)
    return model.eval()


def matching_partitions(out, topology, pool, seed, fit, val):
    name = f"{pool}_{seed}.json"
    ids = {"fit": seed_ids(fit), "validation": seed_ids(val)}
    source = topology / "partitions" / name
    if source.exists() and json.loads(source.read_text(encoding="utf-8")) != ids:
        raise ValueError(f"Source split differs from the topology study: {source}")
    atomic_json(out / "partitions" / name, ids)


def summarize(out, topology, pools):
    rows = []
    cells = []
    for row in (r for pool in pools for r in POOL_ROWS[pool]):
        n = json.loads(cohort_path(row).read_text(encoding="utf-8"))["n_full"]
        roster = np.arange(n)
        events = {}
        for label in ARM_NAMES:
            path = out if label in COMPONENTS else topology
            files = [path / "events" / str(row) / f"{label}_{seed}.csv.gz" for seed in SEEDS]
            if not all(file.exists() for file in files):
                continue
            frames = []
            for seed, file in zip(SEEDS, files, strict=True):
                frame = pd.read_csv(file)
                if not np.array_equal(frame.scenario, roster) or not frame.arm.eq(label).all():
                    raise ValueError(f"Invalid clean cohort in {file}")
                rows.append({"row": row, "arm": label, "seed": seed, **score_summary(frame)})
                frames.append(frame[["scenario", "target", "rank"]].assign(seed=seed))
            events[label] = pd.concat(frames).set_index(["seed", "scenario", "target"])["rank"].eq(1).astype(float)
        for item, lhs, rhs in CONTRASTS:
            if lhs not in events or rhs not in events:
                continue
            if not events[lhs].index.equals(events[rhs].index):
                raise ValueError(f"Unmatched scenario, seed or target in row {row} for {item}")
            if rhs in COMPONENTS:
                pool = next(pool for pool, targets in POOL_ROWS.items() if row in targets)
                for seed in SEEDS:
                    name = f"{pool}_{seed}.json"
                    if sha256(out / "partitions" / name) != sha256(topology / "partitions" / name):
                        raise ValueError(f"Source splits differ for row {row}, seed {seed}")
            differences = (events[lhs] - events[rhs]).rename("delta").reset_index()
            cells.append({"row": row, "component": item, "with_component": lhs, "without_component": rhs,
                          "with_top1": events[lhs].mean(), "without_top1": events[rhs].mean(),
                          **bootstrap_paired(differences, len(CONTRASTS))})
    if rows:
        atomic_csv(out / "clean_architecture_by_seed.csv", pd.DataFrame(rows)[["row", "arm", "seed", "n", *METRICS]])
    if cells:
        atomic_csv(out / "clean_architecture_contrasts.csv", pd.DataFrame(cells))
    return len(cells)


def run(out, topology, pools, device, smoke):
    inputs = {"mode": "clean fit and clean test", "arms": list(COMPONENTS), "seeds": list(SEEDS),
              "pool_rows": {str(pool): list(POOL_ROWS[pool]) for pool in pools},
              "script_sha256": sha256(Path(__file__)), "topology_manifest_sha256": sha256(topology / "manifest.json")}
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != inputs:
        raise ValueError(f"Clean component inputs changed: {manifest}")
    if not manifest.exists():
        atomic_json(manifest, inputs)
    for pool in pools:
        train, config = load_test_dataset(ROOT, SPLITS[pool], role="train")
        if smoke:
            train = train.subset(np.arange(min(96, len(train))))
        models = {}
        for seed in SEEDS[:1] if smoke else SEEDS:
            spec, selected, _ = clean_recipe(pool, seed)
            if smoke:
                spec = replace(spec, epochs=1)
            fit, val = source_view(train, spec, seed)
            if not smoke:
                matching_partitions(out, topology, pool, seed, fit, val)
            for arm in COMPONENTS:
                models[arm, seed] = fit_component(out, pool, seed, arm, spec, selected, fit, val, config, device).cpu()
        del train, fit, val
        for row in POOL_ROWS[pool][:1] if smoke else POOL_ROWS[pool]:
            hub = Hub(row, cohort_path(row), device)
            if smoke:
                hub.full_ids = hub.full_ids[:16]
            for (arm, seed), model in models.items():
                output = out / "events" / str(row) / f"{arm}_{seed}.csv.gz"
                if not output.exists():
                    score_row(hub, model.to(device), arm, output)
                    model.cpu()
            del hub
        if not smoke:
            summarize(out, topology, pools)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--topology", required=True, type=Path)
    parser.add_argument("--pools", nargs="+", type=int, choices=tuple(POOL_ROWS), default=(7, 8, 9, 2, 3))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--wait-for-topology", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if not args.summarize:
        out = args.out / "smoke" if args.smoke else args.out
        run(out, args.topology, args.pools, torch.device(args.device), args.smoke)
    if args.smoke:
        return
    expected = len(CONTRASTS) * sum(len(POOL_ROWS[pool]) for pool in args.pools)
    while summarize(args.out, args.topology, args.pools) < expected and args.wait_for_topology:
        log = (args.topology / "runner.log").read_text(encoding="utf-8", errors="replace")
        if "Traceback (most recent call last)" in log:
            raise RuntimeError("Topology study failed. Component results remain resumable.")
        time.sleep(60)


if __name__ == "__main__":
    main()
