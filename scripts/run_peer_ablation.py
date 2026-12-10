"""Fit and replay controlled PeerGNN ablations with frozen reference checkpoints."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from run_paper_noise import REPORTS, ROOT, SPLITS, load_test_dataset, score as archived_score
from score_peer_expert_fusion import FusionSource
from data.paths import adjacency_relative, feature_relative, require_data_root, resolve_release_file
from data.splits import split_spec_by_name
from models.baselines.factory import build_scorer
from models.proposed.contrast_gnn import N_BASE, N_CONTRAST, N_FEATURES, TYPE_CHANNEL
from models.proposed.peer_expert_fusion import PeerExpertFusion
from training.batching import AdaptiveBatcher
from training.config import load_train_config
from training.dataset import split_train_val
from training.experiment import load_experiment
from training.robustness import fit_robustness_calibration
from training.run import _snapshot_state, _train_ggnn
from training.seeds import seed_everything

from peer_ablation_eval import (
    Hub, MECHANISM_ROWS, NOISE_SEEDS, PRIMARY, REFIT_ROWS, REPLAY_ARMS, SEEDS,
    atomic_json, evaluate, fusion_scores, source_margin, summarize,
)


LOG = logging.getLogger("peer_ablation")
STUDY = REPORTS / "peer_noise_transfer"
ROLES = FusionSource.roles
POOLS = {2: 2, 4: 2, 6: 2, 7: 7, 9: 9}
MECHANISM = {
    "raw_node": ("raw", "none", False, True),
    "base_node": ("base", "none", False, True),
    "rank_node": ("rank", "none", False, True),
    "z_node": ("z", "none", False, True),
    "rank_z_node": ("rank_z", "none", False, True),
    "f43_node": ("full", "none", False, True),
    "raw_adjacency": ("raw", "adjacency", False, True),
    "f43_adjacency": ("full", "adjacency", False, True),
    "f43_direction": ("full", "direction", False, True),
    "f43_edge": ("full", "full", False, True),
    "f43_full": ("full", "full", True, True),
    "f43_no_film": ("full", "full", True, False),
}
REFIT = {
    "refit_full": ("full", "full"),
    "refit_no_rank_z": ("no_rank_z", "full"),
    "refit_no_electrical_edge": ("full", "direction"),
}


@dataclass(frozen=True)
class Fit:
    pool: int
    arm: str
    role: str
    seed: int

    def path(self, out):
        return out / "fits" / f"row{self.pool}" / self.arm / f"{self.role}_{self.seed}.pt"


FITS = tuple(Fit(pool, arm, ROLES[0], seed)
             for pool in (2, 7, 9) for seed in SEEDS for arm in MECHANISM) + tuple(
    Fit(2, arm, role, seed) for seed in SEEDS for role in ROLES for arm in REFIT
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def seed_ids(dataset):
    return {f"{feeder}/{fault}": ids.tolist()
            for (feeder, fault), ids in dataset.grouped_local_indices().items()}


def config_and_protocol():
    config = load_train_config(ROOT / "configs/train.yaml", repo_root=ROOT)
    protocol = yaml.safe_load(config.protocol_path.read_text(encoding="utf-8"))
    return config, protocol


def reference_descriptor(row, seed):
    source = FusionSource(row, seed, shared_source=True)
    members = {}
    for role, (summary, configs), expected in zip(ROLES, source.specs, source.weight_digests, strict=True):
        if role == "periodic_clean" and source.shared_clean is not None:
            path = ROOT / source.shared_clean["weights"][str(seed)]["path"]
            spec = ROOT / source.shared_clean["config"]
            summary = None
        else:
            path = summary.parent / "artifacts/contrast_gnn.pt"
            spec = configs / f"{summary.parents[1].name}.yaml"
        members[role] = {"weights": relative(path), "sha256": expected, "config": relative(spec),
                         "summary": relative(summary) if summary is not None else None}
    return members


def study_inputs():
    _, protocol = config_and_protocol()
    data_root = require_data_root(ROOT, protocol["data"]["extracted_candidates"])
    paths = set()
    for name in SPLITS.values():
        split = split_spec_by_name(protocol, name)
        for role, feeders in (("train", split.train_feeders), ("test", split.test_feeders)):
            for feeder in feeders:
                paths.add(resolve_release_file(data_root, adjacency_relative(feeder)))
                for fault in split.fault_types_for(role):
                    paths.add(resolve_release_file(data_root, feature_relative(feeder, fault)))
                    if fault == "LLL":
                        paths.add(resolve_release_file(data_root, feature_relative(feeder, "LLG")))
    return paths


def cohort_path(row):
    return REPORTS / f"paper_noise/results/cohort_row{row}.json"


def freeze(out):
    refs = {f"{row}/{seed}": reference_descriptor(row, seed) for row in SPLITS for seed in SEEDS}
    inputs = study_inputs()
    for members in refs.values():
        for member in members.values():
            inputs.add(ROOT / member["config"])
            if member["summary"] is not None:
                inputs.add(ROOT / member["summary"])
    inputs.update(cohort_path(row) for row in SPLITS)
    inputs.update(ROOT / p for p in ("configs/train.yaml", "configs/protocol.yaml",
                                   "scripts/run_peer_ablation.py", "scripts/peer_ablation_eval.py",
                                   "scripts/run_paper_noise.py", "scripts/score_peer_expert_fusion.py",
                                   "metrics/localization.py", "data/measurement_noise.py"))
    for folder in ("training", "models/proposed"):
        inputs.update((ROOT / folder).glob("*.py"))
    inputs.add(ROOT / "models/baselines/factory.py")
    inputs.update((STUDY / f"configs/peer_linear_row{pool}.yaml") for pool in (2, 7, 9))
    identity = {"mechanism_arms": MECHANISM, "refit_arms": REFIT, "primary": PRIMARY,
                "seeds": SEEDS, "draws": NOISE_SEEDS, "reference": refs,
                "torch": torch.__version__, "fit_count": len(FITS)}
    path = out / "manifest.json"
    serial_identity = json.loads(json.dumps(identity))
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["study"] != serial_identity:
            raise ValueError(f"Different study roster or checkpoints in {out}")
        if set(manifest["inputs"]) != {relative(p) for p in inputs}:
            raise ValueError("Input roster differs from the frozen manifest")
        # Content checks are cheap for code and configuration. Large release tensors are
        # checked when their size or modification time changes.
        for name, record in manifest["inputs"].items():
            file = ROOT / name
            stat = file.stat()
            if (file.suffix != ".pt" or stat.st_size != record["size"] or
                stat.st_mtime_ns != record["mtime_ns"]):
                if sha256(file) != record["sha256"]:
                    raise ValueError(f"Frozen input changed: {name}")
        return
    checkpoints = {member["weights"]: member["sha256"] for members in refs.values() for member in members.values()}
    for name, expected in checkpoints.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Reference checkpoint hash differs: {name}")
    records = {}
    for file in sorted(inputs):
        stat = file.stat()
        records[relative(file)] = {"sha256": sha256(file), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    atomic_json(path, {"study": identity, "inputs": records})


def mask_input(module, args):
    return (args[0].masked_fill(~module.study_keep, 0),)


def set_input_mask(module, keep):
    module.register_buffer("study_keep", keep, persistent=False)
    module.register_forward_pre_hook(mask_input)


def no_film(_module, _args, output):
    return torch.zeros_like(output)


def apply_arm(model, *, node, edges, pooling=True, film=True):
    if model.n_input_features != N_FEATURES:
        raise ValueError("Ablation expects the unextended f43 feature layout")
    if node != "full":
        keep = torch.zeros(N_FEATURES, dtype=torch.bool)
        keep[:TYPE_CHANNEL if node == "raw" else N_BASE] = True
        if node in {"rank", "rank_z"}:
            keep[N_BASE:N_BASE + N_CONTRAST] = True
        if node == "no_rank_z":
            keep[N_BASE + N_CONTRAST:N_BASE + 2 * N_CONTRAST] = True
        if node in {"z", "rank_z"}:
            keep[-N_CONTRAST:] = True
        set_input_mask(model.in_proj, keep.repeat_interleave(model.d_embed))
    if edges == "none":
        model.layers = torch.nn.ModuleList()
        model.edge_mlp = None
        model.graph_layers = 0
    elif edges != "full":
        keep = torch.zeros(2 * N_CONTRAST + 1, dtype=torch.bool)
        keep[-1] = edges == "direction"
        set_input_mask(model.edge_mlp, keep)
    if not pooling:
        for layer in model.layers:
            layer.virtual_node = False
            del layer.ctx_norm, layer.ctx
    if not film:
        for block in model.blocks:
            block.film.register_forward_hook(no_film)
            block.film.requires_grad_(False)
    return model


@lru_cache(maxsize=18)
def training_recipe(job):
    if job.arm in MECHANISM:
        return load_experiment(STUDY / f"configs/peer_linear_row{job.pool}.yaml"), {}
    ref = reference_descriptor(2, job.seed)[job.role]
    spec = replace(load_experiment(ROOT / ref["config"]), split=SPLITS[2], grid=None)
    if ref["summary"] is None:
        archive = torch.load(ROOT / ref["weights"], map_location="cpu", weights_only=True)
        selected = archive["selected"]
    else:
        selected = json.loads((ROOT / ref["summary"]).read_text(encoding="utf-8"))["selected"]
    return spec, {key: selected[key] for key in ("graph_layers", "mlp_blocks", "lr", "T", "message_steps")
                  if key in selected}


def make_model(job, spec, selected):
    if job.arm in MECHANISM:
        node, edges, pooling, film = MECHANISM[job.arm]
    else:
        node, edges = REFIT[job.arm]
        pooling, film = True, True
    model = build_scorer(spec, seed=job.seed, overrides=selected)
    return apply_arm(model, node=node, edges=edges, pooling=pooling, film=film)


class MatchedBatcher(AdaptiveBatcher):
    def halve(self, feeder, n_nodes, *, training):
        if training:
            raise RuntimeError(f"Training batch exceeded GPU memory on {feeder}; retry the matched group")
        return super().halve(feeder, n_nodes, training=training)


def source_view(dataset, spec, seed):
    return split_train_val(dataset, fraction=spec.val_fraction, seed=seed, mode=spec.val_split,
                           val_feeders=spec.val_feeders, forbidden_feeders=("DISCOp21", "EPRIckt24"))


def fit_one(out, job, dataset, config, device, cap=0, partitions=None):
    path = job.path(out)
    if path.is_file():
        return
    spec, fixed = training_recipe(job)
    if cap:
        dataset = dataset.subset(np.arange(min(len(dataset), cap)))
        spec = replace(spec, epochs=1)
    partitions = {} if partitions is None else partitions
    key = (job.seed, spec.val_fraction, spec.val_split, spec.val_feeders)
    if key not in partitions:
        fit, val = source_view(dataset, spec, job.seed)
        partitions[key] = (fit, val, {"fit": seed_ids(fit), "validation": seed_ids(val)}, {})
    fit, val, members, calibration = partitions[key]
    selected = dict(fixed)
    if spec.noise_augment:
        if not calibration:
            calibration.update(fit_robustness_calibration(fit, seed=job.seed, deadband=False))
        selected.update(calibration)
    family = "mechanism" if job.arm in MECHANISM else job.role
    partition = out / "partitions" / f"row{job.pool}_{family}_{job.seed}.json"
    if partition.is_file():
        if json.loads(partition.read_text(encoding="utf-8")) != members:
            raise ValueError(f"Source partition differs: {partition}")
    else:
        atomic_json(partition, members)
    seed_everything(job.seed)
    model = make_model(job, spec, selected).to(device)
    params = sum(p.numel() for p in model.parameters())
    steps = int(selected.get("T", selected.get("message_steps", spec.message_steps)))
    batcher = MatchedBatcher(config.batch_size_scenarios, config.node_slot_budget, steps,
                            config.eval_batch_multiplier)
    started = perf_counter()
    LOG.info("Fit row %s %s %s seed %s (%s fit, %s val)", job.pool, job.arm, job.role, job.seed, len(fit), len(val))
    model, loss, epochs = _train_ggnn(
        model, fit, val, learning_rate=float(selected.get("lr", spec.learning_rate)), epochs=spec.epochs,
        patience=spec.patience, seed=job.seed, device=device, logger=LOG, model_id=job.arm, batcher=batcher,
    )
    margin = source_margin(model.eval(), val, device, batcher) if job.arm == "f43_direction" else None
    identity = {"job": vars(job), "selected": selected, "parameters": params, "epochs": epochs,
                "loss": loss, "source_margin": margin, "batch_sizes": batcher.snapshot(),
                "batch_limit": config.batch_size_scenarios, "seconds": perf_counter() - started}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": _snapshot_state(model), **identity}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    atomic_json(path.with_suffix(".json"), {**identity, "sha256": sha256(path)})
    LOG.info("Saved %s (%.1f s)", path.name, identity["seconds"])


def load_fit(out, job, device):
    path = job.path(out)
    if not path.is_file():
        raise FileNotFoundError(f"Missing fit: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["job"] != vars(job):
        raise ValueError(f"Checkpoint identity differs: {path}")
    sidecar = path.with_suffix(".json")
    if not sidecar.exists():
        atomic_json(sidecar, {**{k: v for k, v in state.items() if k != "weights"}, "sha256": sha256(path)})
    elif json.loads(sidecar.read_text(encoding="utf-8"))["sha256"] != sha256(path):
        raise ValueError(f"Fit checkpoint changed: {path}")
    spec, _ = training_recipe(job)
    model = make_model(job, spec, state["selected"])
    model.load_state_dict(state["weights"])
    return model.to(device).eval(), state["source_margin"]


def fit(out, device, rows, seeds, cap=0):
    for pool in (2, 7, 9):
        jobs = [j for j in FITS if j.pool == pool and j.pool in rows and j.seed in seeds]
        missing = [j for j in jobs if not j.path(out).exists()]
        if not missing:
            continue
        LOG.info("Pool %s remaining fits %s/%s", pool, len(missing), len(jobs))
        dataset, config = load_test_dataset(ROOT, SPLITS[pool], role="train")
        partitions = {}
        for group in ("mechanism", *ROLES):
            members = [j for j in jobs if ("mechanism" if j.arm in MECHANISM else j.role) == group]
            if not members:
                continue
            group_file = out / "partitions" / f"row{pool}_{group}_batch.json"
            batch_size = config.batch_size_scenarios
            if group_file.exists():
                batch_size = json.loads(group_file.read_text(encoding="utf-8"))["batch_size"]
            while True:
                try:
                    for job in members:
                        fit_one(out, job, dataset, replace(config, batch_size_scenarios=batch_size), device,
                                cap, partitions)
                    break
                except RuntimeError as exc:
                    if "Training batch exceeded GPU memory" not in str(exc) or batch_size == 1:
                        raise
                    LOG.warning("Restarting matched group %s/%s with batch cap %s", pool, group, batch_size // 2)
                batch_size = max(1, batch_size // 2)
                # Relocate completed attempts, including other seeds, before rerunning the group.
                for member in FITS:
                    if member.pool != pool or ("mechanism" if member.arm in MECHANISM else member.role) != group:
                        continue
                    path = member.path(out)
                    for file in (path, path.with_suffix(".json")):
                        if file.exists():
                            backup = out / "superseded" / f"cap{batch_size}" / file.relative_to(out)
                            backup.parent.mkdir(parents=True, exist_ok=True)
                            file.replace(backup)
                atomic_json(group_file, {"batch_size": batch_size})
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        del dataset, partitions


def replay_predictor(row, seed, device):
    reference = FusionSource(row, seed, shared_source=True)
    reference.load(device)
    return reference, lambda host, x, edges: fusion_scores(reference.model, host, x, edges, replay=True)


def score_jobs(out, device, rows, seeds, stage):
    for row in rows:
        possible = ("replay",) if stage == "replay" else (stage,) if stage != "all" else (
            "replay", "mechanism", "refit",
        )
        applicable = [name for name in possible if name == "replay" or
                      (name == "mechanism" and row in MECHANISM_ROWS) or (name == "refit" and row in REFIT_ROWS)]
        hub = Hub(row, cohort_path(row), device) if applicable else None
        for name in applicable:
            for seed in seeds:
                if name == "replay":
                    path = out / "scores" / name / str(row) / f"{seed}.csv.gz"
                    if not path.exists():
                        reference, predictor = replay_predictor(row, seed, device)
                        evaluate(hub, path, predictor)
                        del reference, predictor
                elif name == "mechanism":
                    for arm in MECHANISM:
                        path = out / "scores" / name / str(row) / f"{arm}_{seed}.csv.gz"
                        if path.exists():
                            continue
                        job = Fit(POOLS[row], arm, ROLES[0], seed)
                        model, _ = load_fit(out, job, device)
                        evaluate(hub, path, lambda _host, x, edges: {arm: model.encode(x, edges)})
                        del model
                else:
                    for arm in REFIT:
                        path = out / "scores" / name / str(row) / f"{arm}_{seed}.csv.gz"
                        if path.exists():
                            continue
                        experts = [load_fit(out, Fit(2, arm, role, seed), device)[0] for role in ROLES]
                        model = PeerExpertFusion(*experts).to(device).eval()
                        evaluate(hub, path, lambda host, x, edges: fusion_scores(model, host, x, edges, arm=arm))
                        del model, experts
        del hub


def smoke(out, device):
    hub = Hub(2, cohort_path(2), device)
    reference, predictor = replay_predictor(2, 42, device)
    # Check both genuinely clean and perturbed inputs against the production encoder.
    ids = hub.noise_ids[:8]
    for db in (None, 20):
        host, x, edges = hub.input_batch(ids, db, 2026)
        with torch.inference_mode():
            results = predictor(host, x, edges)
            torch.testing.assert_close(results["weighted"][0], reference.model.encode(x, edges), atol=1e-5, rtol=1e-4)
            if db is None:
                torch.testing.assert_close(results["mean"][0], results["weighted"][0], atol=1e-6, rtol=1e-6)
    # Recompute the archived row and seed with its original metric and scenario ordering.
    history = REPORTS / "peer_noise_transfer/expert_fusion_shared_source/row2_42.csv"
    import pandas as pd
    from run_paper_noise import METRICS
    recorded = pd.read_csv(history, dtype={"condition": str}).set_index("condition")
    full = next(archived_score(reference, hub.cache, hub.full_ids, device, [], None))
    for metric in METRICS:
        np.testing.assert_allclose(full[metric], recorded.at["clean_full", metric], atol=1e-7, rtol=1e-5)
    for result in archived_score(reference, hub.cache, hub.noise_ids, device, [2026], hub.rms):
        condition = result["condition"]
        if condition != "clean":
            for metric in METRICS:
                np.testing.assert_allclose(result[metric], recorded.at[condition, metric], atol=1e-7, rtol=1e-5)
    del hub, reference, predictor
    dataset, config = load_test_dataset(ROOT, SPLITS[2], role="train")
    scratch = out / "smoke"
    job = Fit(2, "rank_node", "linear", 42)
    fit_one(scratch, job, dataset, config, device, cap=96)
    fitted, _ = load_fit(scratch, job, device)
    kept = fitted.in_proj.study_keep.reshape(N_FEATURES, fitted.d_embed)
    if not kept[:N_BASE + N_CONTRAST].all() or kept[N_BASE + N_CONTRAST:].any() or len(fitted.layers):
        raise ValueError("Rank-only scorer mask or topology differs from the planned ablation")
    atomic_json(out / "smoke_passed.json", {"archived_reference": relative(history), "device": str(device)})
    LOG.info("Smoke and archived replay passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "fit", "score", "summarize", "run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows", nargs="+", type=int, choices=tuple(SPLITS), default=list(SPLITS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--stage", choices=("all", "replay", "mechanism", "refit"), default="all")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    if args.mode == "run" and (set(args.rows) != set(SPLITS) or set(args.seeds) != set(SEEDS)):
        parser.error("Use fit or score for a subset. run builds the full report.")
    freeze(args.out)
    if args.mode in {"smoke", "run"} and not (args.out / "smoke_passed.json").exists():
        smoke(args.out, device)
    if args.mode == "run":
        score_jobs(args.out, device, args.rows, args.seeds, "replay")
    if args.mode in {"fit", "run"}:
        fit(args.out, device, args.rows, args.seeds)
    if args.mode in {"score", "run"}:
        score_jobs(args.out, device, args.rows, args.seeds, args.stage if args.mode == "score" else "all")
    if args.mode in {"summarize", "run"}:
        summarize(args.out, MECHANISM, REFIT, FITS)


if __name__ == "__main__":
    main()
