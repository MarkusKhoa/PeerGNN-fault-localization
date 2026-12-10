"""Run the locked PeerGNN A1–A8 paper ablation.

The backbone study uses matched refits and raw snapshot inference. The fusion
study uses the archived triplets and fits only a constant mixture of logits.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import lru_cache
import json
import logging
from pathlib import Path
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from run_paper_noise import REPORTS, ROOT, SPLITS, load_test_dataset
from models.baselines.factory import build_scorer
from models.proposed.contrast_gnn import N_BASE, N_CONTRAST, N_FEATURES, ContrastGnn, within_group_z
from peer_ablation_eval import Hub, NOISE_LEVELS, NOISE_SEEDS, SEEDS, atomic_json, evaluate, read_scores
from run_peer_ablation import (
    Fit, MatchedBatcher, apply_arm, cohort_path, config_and_protocol, reference_descriptor,
    relative, seed_ids, set_input_mask, sha256, source_view, study_inputs,
)
from training.experiment import load_experiment
from training.robustness import fit_robustness_calibration
from training.run import _snapshot_state, _train_ggnn
from training.seeds import seed_everything


LOG = logging.getLogger("peer_paper_wrapup")
ARCHIVE = REPORTS / "peer_ablation/20261202-paper"
STUDY = REPORTS / "peer_noise_transfer"
DEST = REPORTS / "peer_ablation/20261205-paper-wrapup"
POOL_OF = {2: 2, 3: 3, 4: 2, 6: 2, 7: 7, 8: 8, 9: 9}
MECHANISM_ROWS = (2, 6, 9)
EDGE_ROWS = (*MECHANISM_ROWS, 7)
ARCHIVE_ARMS = ("f43_full", "f43_no_film", "f43_edge")
ARCHIVE_ROWS = (2, 4, 6, 7, 9)
REPRESENTATION_ARMS = ("backbone_raw", "backbone_base", "no_midrank", "no_max_scaled", "no_type_z", "global_z")
EDGE_ARMS = ("edge_none", "edge_score_only", "edge_message_only")
NEW_JOBS = tuple(
    Fit(pool, arm, "linear", seed)
    for pool in (2, 7, 9)
    for arm in ((*REPRESENTATION_ARMS, "periodic_matched", *EDGE_ARMS) if pool != 7 else EDGE_ARMS)
    for seed in SEEDS
)
ARM_ROWS = {arm: MECHANISM_ROWS for arm in (*REPRESENTATION_ARMS, "periodic_matched")}
ARM_ROWS.update({arm: EDGE_ROWS for arm in EDGE_ARMS})


@lru_cache(maxsize=None)
def recipe(pool):
    return load_experiment(STUDY / f"configs/peer_linear_row{pool}.yaml")


def global_node_inputs(self, x, observed=None):
    if observed is not None:
        raise ValueError("The matched global-z comparison uses complete measurements")
    inputs = ContrastGnn._prepare_node_inputs(self, x)
    z = within_group_z(inputs.contrast, torch.zeros_like(inputs.node_type), n_groups=1)
    features = torch.cat([inputs.features[..., :-N_CONTRAST], z], dim=-1)
    return inputs._replace(features=features)


def zero_projection(_module, _args, output):
    return torch.zeros_like(output)


def build_job(job, spec, overrides):
    if job.arm == "periodic_matched":
        spec = replace(spec, numeric_embedding="periodic")
    model = build_scorer(spec, seed=job.seed, overrides=overrides)
    if job.arm in {"backbone_raw", "backbone_base"}:
        return apply_arm(model, node=job.arm.removeprefix("backbone_"), edges="full")
    if job.arm in {"f43_no_film", "f43_edge"}:
        return apply_arm(model, node="full", edges="full",
                         pooling=job.arm != "f43_edge", film=job.arm != "f43_no_film")
    if job.arm in {"no_midrank", "no_max_scaled", "no_type_z"}:
        group = ("no_midrank", "no_max_scaled", "no_type_z").index(job.arm)
        start = N_BASE + group * N_CONTRAST
        keep = torch.ones(N_FEATURES, dtype=torch.bool)
        keep[start:start + N_CONTRAST] = False
        set_input_mask(model.in_proj, keep.repeat_interleave(model.d_embed))
    if job.arm == "global_z":
        model._prepare_node_inputs = MethodType(global_node_inputs, model)
    if job.arm in EDGE_ARMS:
        # Zero the projected terms on the regular encode path. Masking the raw
        # edge vector would leave the edge MLP's learned affine bias active.
        for layer in model.layers:
            if job.arm != "edge_score_only":
                layer.attn_edge.register_forward_hook(zero_projection)
                layer.attn_edge.requires_grad_(False)
            if job.arm != "edge_message_only":
                layer.attn_msg_edge.register_forward_hook(zero_projection)
                layer.attn_msg_edge.requires_grad_(False)
        if job.arm == "edge_none":
            model.edge_mlp.requires_grad_(False)
    return model


def archived_fit(pool, arm, seed):
    return Fit(pool, arm, "linear", seed).path(ARCHIVE)


def file_record(path, old_record=None):
    stat = path.stat()
    stamp = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if (old_record is not None and stat.st_size == old_record["size"]
            and stat.st_mtime_ns == old_record["mtime_ns"] and path.suffix == ".pt"):
        digest = old_record["sha256"]
    else:
        digest = sha256(path)
    return {"sha256": digest, **stamp}


def freeze(out):
    """Pin reference checkpoints, the exact cohorts, source data and matched arm definitions."""
    path = out / "manifest.json"
    prior = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    archived = json.loads((ARCHIVE / "manifest.json").read_text(encoding="utf-8"))
    refs = {f"{row}/{seed}": reference_descriptor(row, seed) for row in SPLITS for seed in SEEDS}
    release = study_inputs()
    paths = release | {cohort_path(row) for row in SPLITS}
    paths.update(ROOT / name for name in (
        "configs/train.yaml", "configs/protocol.yaml", "scripts/run_peer_paper_wrapup.py",
        "scripts/run_peer_ablation.py", "scripts/peer_ablation_eval.py", "scripts/run_paper_noise.py",
        "scripts/score_peer_expert_fusion.py", "data/measurement_noise.py", "metrics/localization.py",
        "models/baselines/factory.py",
    ))
    paths.update((ROOT / "training").glob("*.py"))
    paths.update((ROOT / "models/proposed").glob("*.py"))
    paths.update(recipe(pool).source_path for pool in (2, 7, 9))
    paths.add(ARCHIVE / "manifest.json")
    paths.add(ARCHIVE / "archive_replay.csv")
    paths.add(ARCHIVE / "scores_by_seed_draw.csv")
    paths.update(ARCHIVE / "scores/replay" / str(row) / f"{seed}.csv.gz"
                 for row in SPLITS for seed in SEEDS)
    contrast_csv = REPORTS / "peer_ablation/20261203-periodic-clean-components/clean_architecture_contrasts.csv"
    paths.add(contrast_csv)
    for members in refs.values():
        for record in members.values():
            paths.add(ROOT / record["config"])
            paths.add(ROOT / record["weights"])
            if record["summary"]:
                paths.add(ROOT / record["summary"])

    reusable = {}
    for pool in (2, 7, 9):
        keep = True
        for seed in SEEDS:
            partition = ARCHIVE / "partitions" / f"row{pool}_mechanism_{seed}.json"
            keep &= partition.is_file()
            if partition.is_file():
                paths.add(partition)
            for arm in ARCHIVE_ARMS:
                weights = archived_fit(pool, arm, seed)
                sidecar = weights.with_suffix(".json")
                if not weights.is_file() or not sidecar.is_file():
                    keep = False
                    continue
                paths.update((weights, sidecar))
                info = json.loads(sidecar.read_text(encoding="utf-8"))
                identity = vars(Fit(pool, arm, "linear", seed))
                keep &= (info["job"] == identity and sha256(weights) == info["sha256"]
                         and info["batch_limit"] == config_and_protocol()[0].batch_size_scenarios)
        reusable[str(pool)] = bool(keep)
    for row in ARCHIVE_ROWS:
        if reusable[str(POOL_OF[row])]:
            paths.update(score_path for arm in ARCHIVE_ARMS for seed in SEEDS
                         if (score_path := archive_score(row, arm, seed)).is_file())

    records = {}
    for item in sorted(paths):
        name = relative(item)
        old_record = prior.get("inputs", {}).get(name)
        if old_record is None and item in release:
            old_record = archived["inputs"].get(name)
        records[name] = file_record(item, old_record)
    for name in (relative(p) for p in release | {cohort_path(row) for row in SPLITS}):
        original = archived["inputs"].get(name)
        if original is None or records[name]["sha256"] != original["sha256"]:
            raise ValueError(f"Input differs from the archived paired benchmark: {name}")
    for members in refs.values():
        for record in members.values():
            if records[record["weights"]]["sha256"] != record["sha256"]:
                raise ValueError(f"Reference weight hash differs: {record['weights']}")
    for key, members in refs.items():
        if members != archived["study"]["reference"][key]:
            raise ValueError(f"Reference triplet differs from the archived replay: {key}")

    identity = {
        "study": "PeerGNN paper wrap-up A1–A8",
        "scaling": "as_released",
        "rows": {"backbone": MECHANISM_ROWS, "edge": EDGE_ROWS, "fusion": tuple(SPLITS)},
        "seed": SEEDS, "draw": NOISE_SEEDS, "snr_db": NOISE_LEVELS,
        "jobs": [vars(job) for job in NEW_JOBS],
        "archive_reuse": reusable,
        "references": refs,
        "fixed_fusion": {
            "step": 0.05, "include_uniform": True, "source_draw": 2026,
            "objective": "mean Top-1 with equal weights per source pool, seed and condition",
            "tie_break": ["lower NLL", "nearest uniform", "lexicographic L/C/G"],
        },
        "inputs": records,
    }
    if prior:
        # Identical contents can have a newer modification time after a file copy.
        identity["inputs"] = {k: {**v, "mtime_ns": prior["inputs"].get(k, v)["mtime_ns"]}
                              for k, v in records.items()}
        if prior != json.loads(json.dumps(identity)):
            raise ValueError(f"Frozen inputs or the experimental roster changed in {out}")
    else:
        atomic_json(path, identity)
    return identity


def partition(dataset, pool, seed, reuse):
    spec = recipe(pool)
    fit, val = source_view(dataset, spec, seed)
    identity = {"fit": seed_ids(fit), "validation": seed_ids(val)}
    if reuse:
        previous = ARCHIVE / "partitions" / f"row{pool}_mechanism_{seed}.json"
        if json.loads(previous.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"Source partition no longer matches the archive: {previous}")
    return fit, val, identity


def fit_job(out, job, config, device, split_data):
    path = job.path(out)
    if path.is_file() and path.with_suffix(".json").is_file():
        checked_state(path, job)
        return
    fit, val, _, selected = split_data
    spec = recipe(job.pool)
    seed_everything(job.seed)
    model = build_job(job, spec, selected).to(device)
    batcher = MatchedBatcher(config.batch_size_scenarios, config.node_slot_budget, spec.message_steps,
                            config.eval_batch_multiplier)
    LOG.info("Fit pool %s %s seed %s (%s fit, %s val)", job.pool, job.arm, job.seed, len(fit), len(val))
    start = perf_counter()
    model, loss, epochs = _train_ggnn(
        model, fit, val, learning_rate=spec.learning_rate, epochs=spec.epochs, patience=spec.patience,
        seed=job.seed, device=device, logger=LOG, model_id=job.arm, batcher=batcher,
    )
    info = {
        "job": vars(job), "selected": selected, "loss": loss, "epochs": epochs,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "batch_sizes": batcher.snapshot(), "batch_limit": config.batch_size_scenarios,
        "seconds": perf_counter() - start,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": _snapshot_state(model), **info}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    atomic_json(path.with_suffix(".json"), {**info, "sha256": sha256(path)})
    LOG.info("Saved %s/%s/%s in %.1f s", job.pool, job.arm, job.seed, info["seconds"])


def checked_state(path, job):
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if info["job"] != vars(job) or info["sha256"] != sha256(path):
        raise ValueError(f"Checkpoint identity or digest differs: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def fit_all(out, manifest, device):
    for pool in (2, 9, 7):
        reuse = manifest["archive_reuse"][str(pool)]
        jobs = [job for job in NEW_JOBS if job.pool == pool]
        if not reuse:
            jobs = [Fit(pool, arm, "linear", seed) for arm in ARCHIVE_ARMS for seed in SEEDS] + jobs
        missing = [job for job in jobs if not (job.path(out).is_file()
                                                 and job.path(out).with_suffix(".json").is_file())]
        if not missing:
            continue
        dataset, config = load_test_dataset(ROOT, SPLITS[pool], role="train")
        by_seed = {}
        for seed in SEEDS:
            fit, val, parts = partition(dataset, pool, seed, reuse)
            calibration = fit_robustness_calibration(fit, seed=seed, deadband=False)
            by_seed[seed] = (fit, val, parts, calibration)
            atomic_json(out / "partitions" / f"row{pool}_{seed}.json", parts)
        for job in jobs:
            fit_job(out, job, config, device, by_seed[job.seed])
        del by_seed, dataset


def archive_score(row, arm, seed):
    return ARCHIVE / "scores/mechanism" / str(row) / f"{arm}_{seed}.csv.gz"


def backbone_score(out, row, arm, seed):
    return out / "scores/backbone" / str(row) / f"{arm}_{seed}.csv.gz"


def replay_score(row, seed):
    return ARCHIVE / "scores/replay" / str(row) / f"{seed}.csv.gz"


def backbone_arms(row):
    return (*ARCHIVE_ARMS, *(arm for arm, rows in ARM_ROWS.items() if row in rows))


def selected_score_path(out, manifest, row, arm, seed):
    if arm in ARCHIVE_ARMS and manifest["archive_reuse"][str(POOL_OF[row])]:
        path = archive_score(row, arm, seed)
        if path.is_file():
            return path
    return backbone_score(out, row, arm, seed)


def score_backbones(out, manifest, device):
    for row in ARCHIVE_ROWS:
        cohort = json.loads(cohort_path(row).read_text(encoding="utf-8"))
        hub = None
        for arm in backbone_arms(row):
            for seed in SEEDS:
                path = selected_score_path(out, manifest, row, arm, seed)
                if path.is_file():
                    read_scores(path, (arm,), cohort)
                    continue
                if hub is None:
                    hub = Hub(row, cohort_path(row), device)
                job = Fit(POOL_OF[row], arm, "linear", seed)
                root = ARCHIVE if arm in ARCHIVE_ARMS and manifest["archive_reuse"][str(job.pool)] else out
                saved = checked_state(job.path(root), job)
                model = build_job(job, recipe(job.pool), saved["selected"])
                model.load_state_dict(saved["weights"])
                model.to(device).eval()
                evaluate(hub, path, lambda _host, x, edges: {arm: model.encode(x, edges)})
                del model, saved
        del hub


def smoke(out, manifest, device):
    from peer_ablation_eval import fusion_scores
    from run_peer_ablation import replay_predictor

    assert len(NEW_JOBS) == 69
    fit_inputs, config = load_test_dataset(ROOT, SPLITS[2], role="train")
    for pool in (2, 7, 9):
        dataset = fit_inputs if pool == 2 else load_test_dataset(ROOT, SPLITS[pool], role="train")[0]
        for seed in SEEDS:
            fit, val, _ = partition(dataset, pool, seed, manifest["archive_reuse"][str(pool)])
            if set(fit.feeders() | val.feeders()) & {"DISCOp21", "EPRIckt24"}:
                raise ValueError("Target feeder entered a matched training partition")
        del dataset, fit, val
    hub = Hub(2, cohort_path(2), device)
    _, x, edges = hub.input_batch(hub.full_ids[:2], None, 0)
    fit, _, _ = partition(fit_inputs, 2, 42, manifest["archive_reuse"]["2"])
    selected = fit_robustness_calibration(fit, seed=42, deadband=False)
    arch = Fit(2, "f43_full", "linear", 42)
    baseline = build_job(arch, recipe(2), selected).to(device).eval()
    for arm in REPRESENTATION_ARMS:
        model = build_job(Fit(2, arm, "linear", 42), recipe(2), selected).to(device).eval()
        inputs = model._prepare_node_inputs(x)
        original = baseline._prepare_node_inputs(x)
        torch.testing.assert_close(inputs.contrast, original.contrast)
        torch.testing.assert_close(inputs.rank, original.rank)
        torch.testing.assert_close(inputs.node_type, original.node_type)
        if arm == "global_z":
            torch.testing.assert_close(inputs.features[..., :-N_CONTRAST], original.features[..., :-N_CONTRAST])
            expected = within_group_z(original.contrast, torch.zeros_like(inputs.node_type), 1)
            torch.testing.assert_close(inputs.features[..., -N_CONTRAST:], expected)
            assert model.type_emb is not None and all(block.film is not None for block in model.blocks)
        else:
            keep = model.in_proj.study_keep.reshape(N_FEATURES, model.d_embed)
            retained = {"backbone_raw": 8, "backbone_base": 19}.get(arm, 35)
            assert int(keep[:, 0].sum()) == retained
        assert len(model.layers) == len(baseline.layers) == 2
    for arm in EDGE_ARMS:
        model = build_job(Fit(2, arm, "linear", 42), recipe(2), selected).to(device).eval()
        model.load_state_dict(baseline.state_dict())
        edge = torch.ones((1, 3, model.edge_mlp[0].out_features), device=device)
        for standard, layer in zip(baseline.layers, model.layers, strict=True):
            for name, enabled in (("attn_edge", arm == "edge_score_only"),
                                  ("attn_msg_edge", arm == "edge_message_only")):
                expected = getattr(standard, name)(edge)
                torch.testing.assert_close(getattr(layer, name)(edge),
                                           expected if enabled else torch.zeros_like(expected))
        assert torch.isfinite(model.encode(x, edges)).all()
    source, _ = replay_predictor(2, 42, device)
    for level, draw in ((None, 0), (20, NOISE_SEEDS[0])):
        host, x, edges = hub.input_batch(hub.noise_ids[:3], level, draw)
        results = fusion_scores(source.model, host, x, edges, replay=True)
        torch.testing.assert_close(results["weighted"][0], source.model.encode(x, edges),
                                   atol=1e-5, rtol=1e-4)
        if level is None:
            torch.testing.assert_close(results["mean"][0], results["weighted"][0])
            torch.testing.assert_close(results["weighted_no_denoise"][0], results["weighted"][0])
    atomic_json(out / "smoke_passed.json", {"jobs": len(NEW_JOBS), "device": str(device)})
    LOG.info("Smoke verified the paired source partitions, feature masks, projected edge terms and fusion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "fit", "score", "calibrate", "report", "run"))
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    manifest = freeze(args.out)
    if args.mode in {"smoke", "fit", "run"} and not (args.out / "smoke_passed.json").exists():
        smoke(args.out, manifest, device)
    if args.mode in {"fit", "run"}:
        fit_all(args.out, manifest, device)
    if args.mode in {"score", "run"}:
        score_backbones(args.out, manifest, device)
    if args.mode in {"calibrate", "run"}:
        from peer_paper_report import fixed_fusion
        fixed_fusion(args.out, manifest, device)
    if args.mode in {"report", "run"}:
        from peer_paper_report import summarize_paper
        summarize_paper(args.out, manifest)


if __name__ == "__main__":
    main()
