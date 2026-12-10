"""Zero-shot evaluation of saved checkpoints on clean confirmation feeders (EPRIckt7, IEEE37).

Nothing is trained. Each source run's per-seed checkpoint is rebuilt with the hyperparameters that run selected, then
scored on a feeder that no run ever used for training, tuning or design. The module also records the leakage guards:
the test feeder is absent from the checkpoint's training feeders, no scenario is a bit-for-bit copy of a training
scenario, and the node order does not change a trained model's answer.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
import yaml

from data.loaders import load_scenario_batch
from data.paths import require_data_root
from data.splits import split_spec_by_name
from eval.leakage import chance_levels, exact_overlap, location_bootstrap_ci, paired_location_ci, permutation_gap
from models.baselines.factory import build_scorer
from training.batching import AdaptiveBatcher
from training.config import load_train_config
from training.dataset import ScenarioGraphDataset
from training.device import resolve_device
from training.experiment import ExperimentSpec, load_experiment
from training.loop import evaluate, per_scenario_rows

LOG = logging.getLogger("fresh_feeder")
METRIC_NAMES = ("top1", "top3", "top5", "f1_weighted", "bbe_hops", "bbe_norm", "wbe_hops", "wbe_norm")
FRESH_SPLITS = ("fresh_ckt7", "fresh_ieee37")
CHECKPOINT_FILES = {"contrast_gnn": "contrast_gnn.pt", "b1_ggnn": "b1_ggnn.pt"}


@dataclass(frozen=True)
class Source:
    """One finished run whose per-seed checkpoints are evaluated. ``run_dir`` is relative to reports/step04_train."""

    label: str
    train_set: str
    yaml_path: str
    run_dir: str


SOURCES = (
    Source("ContrastGnn", "row3", "configs/experiments/contrast_gnn.yaml", "20261104T094817Z/contrast_gnn"),
    Source("GGNN", "row3", "configs/experiments/b1_chen_ggnn.yaml", "20261029T042653Z/b1_chen_ggnn"),
    Source("ContrastGnn", "row2", "configs/experiments/contrast_gnn_4feeders.yaml", "20261104T094817Z/contrast_gnn_4feeders"),
    Source("GGNN", "row2", "configs/experiments/b1_chen_ggnn_4feeders.yaml", "20261104T060039Z/b1_chen_ggnn_4feeders"),
)


def scenario_hashes(features: np.ndarray) -> list[str]:
    """Content hash of every scenario's feature matrix (labels and feeder ids are ignored on purpose)."""

    return [hashlib.sha1(np.ascontiguousarray(features[i], dtype=np.float32).tobytes()).hexdigest() for i in range(features.shape[0])]


def seed_dirs(reports: Path, source: Source, seeds: list[int] | None) -> Iterator[tuple[int, Path, dict[str, Any]]]:
    """Per seed: (seed, folder, hyperparameters the run selected for that seed)."""

    run_dir = reports / source.run_dir
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    for entry in summary["selected_per_seed"]:
        seed = int(entry["seed"])
        if seeds is None or seed in seeds:
            yield seed, run_dir / f"seed_{seed}", dict(entry["selected"])


def load_scorer(spec: ExperimentSpec, seed: int, selected: dict[str, Any], seed_dir: Path, device: torch.device) -> torch.nn.Module:
    """Rebuild a model exactly as the source run did and load its checkpoint."""

    scorer = build_scorer(spec, seed=seed, overrides=selected)
    state = torch.load(seed_dir / "artifacts" / CHECKPOINT_FILES[spec.model_id], map_location="cpu")
    scorer.load_state_dict(state)
    return scorer.to(device).eval()


def training_feeders(seed_dir: Path) -> set[str]:
    """Feeders the checkpoint was trained on, read from the run's own evidence file."""

    payload = json.loads((seed_dir / "evidence" / "split.json").read_text(encoding="utf-8"))
    return set(payload["train_feeders"])


def write_seed_tables(out: Path, scores: Any, rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    """metrics.csv and per_scenario.csv in the same layout the step04 run folders use."""

    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    record = {**meta, **{name: float(getattr(scores, name)) for name in METRIC_NAMES}, "n_eval": int(scores.n_scenarios)}
    pd.DataFrame([record]).to_csv(tables / "metrics.csv", index=False)
    pd.DataFrame(rows).to_csv(tables / "per_scenario.csv", index=False)


def run_fresh_feeder_checks(
    workspace: Path,
    out_dir: Path,
    *,
    splits: tuple[str, ...] = FRESH_SPLITS,
    sources: tuple[Source, ...] = SOURCES,
    seeds: list[int] | None = None,
    limit: int | None = None,
    ieee37_alt_types: bool = True,
) -> dict[str, Any]:
    """Score every source checkpoint on every clean feeder and write tables plus ``fresh_feeder_checks.json``."""

    reports = workspace / "reports" / "step04_train"
    config = load_train_config(workspace / "configs" / "train.yaml", repo_root=workspace)
    protocol = yaml.safe_load(config.protocol_path.read_text(encoding="utf-8"))
    data_root = require_data_root(config.workspace_root, protocol["data"]["extracted_candidates"])
    device = resolve_device(config.device_spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"splits": {}, "guards": {}, "runs": {}}

    datasets: dict[str, ScenarioGraphDataset] = {}
    for name in splits:
        spec = split_spec_by_name(protocol, name)
        datasets[name] = ScenarioGraphDataset(data_root, spec, role="test", cap=limit)
    if ieee37_alt_types and "fresh_ieee37" in datasets:
        alt = load_scenario_batch(data_root, "IEEE37", "LL").node_types
        datasets["fresh_ieee37_lltypes"] = datasets["fresh_ieee37"].with_node_types({"IEEE37": alt})
        result["guards"]["ieee37_types_differing_between_SLG_and_LL"] = int(
            (np.asarray(alt).round() != datasets["fresh_ieee37"].feeder_cache("IEEE37", "SLG").batch.node_types.round()).sum()
        )

    for name, dataset in datasets.items():
        feeder = sorted(dataset.feeders())[0]
        cache = dataset.feeder_cache(feeder, "SLG")
        types, targets = cache.batch.node_types, cache.batch.targets
        result["splits"][name] = {
            "feeder": feeder, "n_scenarios": len(dataset), "n_nodes": int(cache.graph.n_nodes),
            "n_locations": int(np.unique(targets).size), **chance_levels(types, targets),
        }

    # Real scenarios for the node-order check: the dev feeder (DISCOp21) and every clean feeder that was loaded.
    permutation_sets: dict[str, ScenarioGraphDataset] = {
        "DISCOp21": ScenarioGraphDataset(data_root, split_spec_by_name(protocol, "unseen_feeder"), role="test", cap=8)
    }
    permutation_sets.update({name: ds for name, ds in datasets.items() if name in splits})
    all_trained_on: set[str] = set()
    for source in sources:
        spec = load_experiment(workspace / source.yaml_path)
        message_steps = spec.message_steps
        for seed, seed_dir, selected in seed_dirs(reports, source, seeds):
            trained_on = training_feeders(seed_dir)
            all_trained_on |= trained_on
            scorer = load_scorer(spec, seed, selected, seed_dir, device)
            steps = int(selected.get("T", selected.get("message_steps", message_steps)))
            batcher = AdaptiveBatcher(
                max_batch=config.batch_size_scenarios,
                node_slot_budget=config.node_slot_budget,
                message_steps=steps,
                eval_multiplier=config.eval_batch_multiplier,
            )
            for name, dataset in datasets.items():
                leaked = dataset.feeders() & trained_on
                if leaked:
                    raise ValueError(f"{source.label} {source.train_set} seed {seed}: test feeder {sorted(leaked)} was in training")
                scores = evaluate(scorer, dataset, dataset.hops_by_feeder(), dataset.diameter_by_feeder(), device, batcher=batcher)
                rows = per_scenario_rows(scorer, dataset, dataset.hops_by_feeder(), device, batcher=batcher)
                target = out_dir / f"{source.label.lower()}_{source.train_set}" / name / f"seed_{seed}"
                write_seed_tables(target, scores, rows, {"source": source.label, "train_set": source.train_set, "split": name, "seed": seed})
                LOG.info("%s %s %s seed %s top1=%.4f", source.label, source.train_set, name, seed, scores.top1)
            if spec.model_id == "contrast_gnn":
                for name, perm_set in permutation_sets.items():
                    feeder = sorted(perm_set.feeders())[0]
                    cache = perm_set.feeder_cache(feeder, "SLG")
                    x = torch.as_tensor(np.asarray(cache.batch.features[:8]), dtype=torch.float32, device=device)
                    gap, same, scale = permutation_gap(scorer, x, cache.edge_index.to(device), seed=seed)
                    result["guards"].setdefault("permutation_gap", {})[f"{source.train_set}_seed{seed}_{name}"] = {
                        "max_logit_diff": gap, "max_abs_logit": scale, "relative_gap": gap / max(scale, 1e-12),
                        "same_argmax": same}
            result["runs"][f"{source.label}_{source.train_set}_seed{seed}"] = {"train_feeders": sorted(trained_on)}
            del scorer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    result["guards"]["exact_duplicates_with_training_feeders"] = exact_duplicate_counts(
        data_root, {name: ds for name, ds in datasets.items() if name in splits}, sorted(all_trained_on)
    )
    result["summary"] = summarise(out_dir, result["splits"])
    (out_dir / "fresh_feeder_checks.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    return result


def exact_duplicate_counts(data_root: Path, datasets: dict[str, ScenarioGraphDataset], train_feeders: list[str]) -> dict[str, int]:
    """Per clean-feeder split, how many scenarios are bit-for-bit copies of an SLG scenario of a training feeder.

    Only feeders with the same node count can match, so the others are skipped without hashing.
    """

    counts: dict[str, int] = {}
    for name, dataset in datasets.items():
        feeder = sorted(dataset.feeders())[0]
        fresh = dataset.feeder_cache(feeder, "SLG").batch
        fresh_hashes = scenario_hashes(np.asarray(fresh.features))
        total = 0
        for train_feeder in train_feeders:
            train_batch = load_scenario_batch(data_root, train_feeder, "SLG")
            if train_batch.n_nodes == fresh.n_nodes:
                total += exact_overlap(fresh_hashes, scenario_hashes(np.asarray(train_batch.features)))
            del train_batch
        counts[name] = total
    return counts


def _load_all_seeds(folder: Path) -> pd.DataFrame:
    return pd.concat([pd.read_csv(p / "tables" / "per_scenario.csv") for p in sorted(folder.glob("seed_*"))], ignore_index=True)


def summarise(out_dir: Path, split_info: dict[str, Any]) -> dict[str, Any]:
    """Per (source, train set, split): metrics over seeds, location-bootstrap interval, and ContrastGnn minus GGNN."""

    summary: dict[str, Any] = {}
    for folder in sorted(p for p in out_dir.iterdir() if p.is_dir()):
        for split_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
            frames, metrics = [], []
            for seed_dir in sorted(split_dir.glob("seed_*")):
                frame = pd.read_csv(seed_dir / "tables" / "per_scenario.csv")
                frame["seed"] = int(seed_dir.name.split("_")[1])
                frames.append(frame)
                metrics.append(pd.read_csv(seed_dir / "tables" / "metrics.csv").iloc[0])
            if not frames:
                continue
            stacked = pd.concat(frames, ignore_index=True)
            table = pd.DataFrame(metrics)
            mean, low, high = location_bootstrap_ci(stacked)
            entry = {name: {"mean": float(table[name].mean()), "std": float(table[name].std(ddof=1)) if len(table) > 1 else 0.0}
                     for name in METRIC_NAMES}
            entry.update({"seeds": [int(s) for s in table["seed"]], "top1_per_seed": [float(v) for v in table["top1"]],
                          "top1_pooled_ci95": [low, high], "top1_pooled": mean})
            chance = split_info.get(split_dir.name, {}).get("uniform")
            if chance:
                entry["top1_over_uniform_chance"] = mean / chance
            summary[f"{folder.name}/{split_dir.name}"] = entry
    for train_set in ("row3", "row2"):
        for split in split_info:
            a, b = out_dir / f"contrastgnn_{train_set}" / split, out_dir / f"ggnn_{train_set}" / split
            if a.is_dir() and b.is_dir():
                mean, low, high = paired_location_ci(_load_all_seeds(a), _load_all_seeds(b))
                summary[f"paired/{train_set}/{split}"] = {"contrast_minus_ggnn_top1": mean, "ci95": [low, high]}
    return summary
