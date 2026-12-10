"""Rebuild trained models from saved weights and score the held-out feeder again.

Nothing here trains. It reads a finished run (summary.json and artifacts/<model_id>.pt per seed), rebuilds the
model from the experiment YAML plus the hyperparameters the run selected, and returns per-scenario rows. A rebuilt
model must reproduce the run's own Top-1; `check_against_summary` makes that a hard check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from data.paths import require_data_root
from data.splits import split_spec_by_name
from models.baselines.factory import build_scorer
from training.batching import AdaptiveBatcher
from training.config import load_train_config
from training.dataset import ScenarioGraphDataset
from training.device import resolve_device
from training.experiment import ExperimentSpec, load_experiment
from training.loop import per_scenario_rows


@dataclass
class TrainedModel:
    """A model rebuilt from a finished run, with what is needed to score it again."""

    stem: str
    seed: int
    spec: ExperimentSpec
    scorer: nn.Module
    selected: dict[str, Any]
    message_steps: int
    metrics: dict[str, float]


def load_trained_model(run_dir: Path, stem: str, seed: int, experiments_dir: Path) -> TrainedModel:
    """Rebuild one seed of one experiment from its saved state_dict."""

    spec = load_experiment(experiments_dir / f"{stem}.yaml")
    seed_dir = run_dir / stem / f"seed_{seed}"
    with (seed_dir / "summary.json").open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    selected = dict(summary.get("selected") or {})
    scorer = build_scorer(spec, seed=seed, overrides=selected)
    weights = torch.load(seed_dir / "artifacts" / f"{spec.model_id}.pt", map_location="cpu", weights_only=True)
    scorer.load_state_dict(weights)
    scorer.eval()
    steps = int(selected.get("T", selected.get("message_steps", spec.message_steps)))
    return TrainedModel(
        stem=stem,
        seed=seed,
        spec=spec,
        scorer=scorer,
        selected=selected,
        message_steps=steps,
        metrics={k: float(v) for k, v in summary["metrics"].items() if isinstance(v, (int, float))},
    )


def load_test_dataset(workspace: Path, split_name: str, role: str = "test") -> tuple[ScenarioGraphDataset, Any]:
    """Dataset of a split, exactly as the training run built it: the held-out feeder (``role="test"``) or the training feeders."""

    config = load_train_config(workspace / "configs" / "train.yaml", repo_root=workspace)
    with config.protocol_path.open("r", encoding="utf-8") as handle:
        protocol = yaml.safe_load(handle)
    data_root = require_data_root(config.workspace_root, protocol["data"]["extracted_candidates"])
    split = split_spec_by_name(protocol, split_name)
    return ScenarioGraphDataset(data_root, split, role=role), config


def rescore(
    model: TrainedModel,
    dataset: ScenarioGraphDataset,
    config: Any,
) -> list[dict[str, float | int | str]]:
    """Per-scenario rows for a rebuilt model on the held-out feeder."""

    device = resolve_device(config.device_spec)
    scorer = model.scorer.to(device)
    batcher = AdaptiveBatcher(
        max_batch=config.batch_size_scenarios,
        node_slot_budget=config.node_slot_budget,
        message_steps=model.message_steps,
        eval_multiplier=config.eval_batch_multiplier,
    )
    return per_scenario_rows(scorer, dataset, dataset.hops_by_feeder(), device, batcher=batcher)


def check_against_summary(rows: list[dict[str, Any]], model: TrainedModel, tolerance: float = 1e-6) -> float:
    """Raise unless the rebuilt model reproduces the run's own Top-1. Returns the difference."""

    top1 = float(np.mean([row["top1"] for row in rows]))
    reported = model.metrics["top1"]
    if abs(top1 - reported) > tolerance:
        raise RuntimeError(
            f"{model.stem} seed {model.seed}: rebuilt Top-1 {top1:.6f} differs from the run's {reported:.6f}"
        )
    return top1 - reported
