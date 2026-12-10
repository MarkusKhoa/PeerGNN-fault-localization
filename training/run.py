"""Library entry for the Step 3 smoke run. Called by scripts/run_train.py."""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import yaml
from torch import nn

from data.filters import ieee37_type_vectors_permuted
from data.graphs import load_feeder_graph
from data.loaders import load_scenario_batch
from data.paths import require_data_root
from data.splits import SplitSpec, split_spec_by_name
from eval.score import score_graphs
from inspection.integrity import dump_json, write_csv
from metrics.localization import LocalizationScores
from models.baselines.factory import build_scorer
from training.config import TrainConfig, load_train_config
from training.dataset import ScenarioGraphDataset, split_train_val
from training.device import resolve_device
from training.experiment import ExperimentSpec, load_experiment, load_experiments_dir, select_runnable_experiments
from training.batching import AdaptiveBatcher
from training.graphs_pyg import batch_to_data_list
from training.loop import (
    SmokeResult,
    evaluate,
    mean_cross_entropy,
    per_scenario_rows,
    require_positive_batch_size,
    train_one_epoch,
)
from training.probe import HarnessProbe, count_parameters
from training.seeds import seed_everything
from training.selection import TrialResult, aggregate_scores, grid_cells, params_tuple, select_best_trial


def utc_now() -> datetime:
    """Current UTC time with tzinfo."""

    return datetime.now(timezone.utc)


def run_id_from(stamp: datetime) -> str:
    """Compact UTC run id used as the report folder name."""

    return stamp.strftime("%Y%m%dT%H%M%SZ")


def setup_logger(log_path: Path) -> logging.Logger:
    """Log to the report folder and stdout."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("run_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def load_capped_graphs(
    data_root: Path,
    feeders: tuple[str, ...],
    fault_types: tuple[str, ...],
    *,
    max_nodes: int,
    cap: int,
) -> tuple[list[Any], dict[str, Any], dict[str, int]]:
    """Load at most `cap` PyG graphs. Refuses feeders with n_nodes > max_nodes."""

    graphs: list[Any] = []
    hops_by_feeder: dict[str, Any] = {}
    diameter_by_feeder: dict[str, int] = {}
    n_feeders = len(feeders)
    if n_feeders < 1:
        raise ValueError("feeders is empty")
    per_feeder = cap // n_feeders
    leftover = cap % n_feeders
    for feeder_index, feeder in enumerate(feeders):
        feeder_cap = per_feeder + (1 if feeder_index < leftover else 0)
        if feeder_cap < 1:
            continue
        feeder_graph = load_feeder_graph(data_root, feeder)
        hops_by_feeder[feeder] = feeder_graph.hops
        diameter_by_feeder[feeder] = feeder_graph.diameter
        taken = 0
        for fault_type in fault_types:
            if taken >= feeder_cap:
                break
            batch = load_scenario_batch(data_root, feeder, fault_type)
            take = batch_to_data_list(
                batch,
                feeder_graph.adjacency_undirected,
                max_nodes=max_nodes,
                limit=feeder_cap - taken,
            )
            graphs.extend(take)
            taken += len(take)
            del batch
            gc.collect()
        del feeder_graph
        gc.collect()
    return graphs, hops_by_feeder, diameter_by_feeder


def ieee37_loader_note(data_root: Path, max_nodes: int) -> dict[str, Any]:
    """Load IEEE37 topology only; do not train on it."""

    graph = load_feeder_graph(data_root, "IEEE37")
    if graph.n_nodes > max_nodes:
        raise ValueError(f"IEEE37 n_nodes {graph.n_nodes} exceeds max_nodes {max_nodes}")
    slg = load_scenario_batch(data_root, "IEEE37", "SLG")
    note: dict[str, Any] = {
        "n_nodes": graph.n_nodes,
        "n_slg_scenarios": slg.n_scenarios,
        "in_chen_table2_splits": False,
        "in_smoke_train": False,
        "types_permuted_slg_vs_ll": None,
    }
    try:
        ll_batch = load_scenario_batch(data_root, "IEEE37", "LL")
        note["types_permuted_slg_vs_ll"] = ieee37_type_vectors_permuted(slg.node_types, ll_batch.node_types)
        del ll_batch
    except FileNotFoundError:
        note["types_permuted_slg_vs_ll"] = None
    del slg, graph
    gc.collect()
    return note


def run_smoke(config: TrainConfig, data_root: Path, logger: logging.Logger) -> tuple[SmokeResult, HarnessProbe]:
    """Train the harness probe on the smoke split and return eval scores."""

    require_positive_batch_size(config.batch_size_scenarios)
    device = resolve_device(config.device_spec)
    seed_everything(config.seed)
    logger.info("device=%s seed=%s", device, config.seed)

    train_graphs, _, _ = load_capped_graphs(
        data_root,
        config.smoke.train_feeders,
        config.smoke.fault_types,
        max_nodes=config.smoke.max_nodes,
        cap=config.smoke.max_train_scenarios,
    )
    eval_graphs, hops, diameters = load_capped_graphs(
        data_root,
        config.smoke.eval_feeders,
        config.smoke.fault_types,
        max_nodes=config.smoke.max_nodes,
        cap=config.smoke.max_eval_scenarios,
    )
    train_feeders = {str(graph.feeder) for graph in train_graphs}
    if "DISCOp21" in train_feeders:
        raise ValueError("DISCOp21 leaked into smoke train graphs")

    model = HarnessProbe(
        in_channels=config.probe.in_channels,
        hidden_dim=config.probe.hidden_dim,
        n_layers=config.probe.n_layers,
        dropout=config.probe.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    last_loss = 0.0
    for epoch in range(config.smoke.max_epochs):
        last_loss = train_one_epoch(model, train_graphs, optimizer, device)
        logger.info("epoch=%s train_loss=%.4f", epoch + 1, last_loss)
    scores = evaluate(model, eval_graphs, hops, diameters, device)
    result = SmokeResult(
        n_params=count_parameters(model),
        train_loss=last_loss,
        eval_scores=scores,
        device=str(device),
        n_train=len(train_graphs),
        n_eval=len(eval_graphs),
        epochs=config.smoke.max_epochs,
    )
    return result, model


def write_smoke_report(
    out_root: Path,
    config: TrainConfig,
    data_root: Path,
    result: SmokeResult,
    ieee37_note: dict[str, Any] | None,
    model: HarnessProbe,
) -> None:
    """Write reports/step04_train/<runid>/ including a probe checkpoint."""

    tables = out_root / "tables"
    evidence_dir = out_root / "evidence"
    artifacts = out_root / "artifacts"
    for folder in (tables, evidence_dir, artifacts):
        folder.mkdir(parents=True, exist_ok=True)
    scores = result.eval_scores
    coverage_rows = [
        {"radius": radius, "coverage": value} for radius, value in sorted(scores.coverage_at_r.items())
    ]
    write_csv(
        tables / "smoke_metrics.csv",
        [
            {
                "architecture": config.probe.name,
                "chen_table2": False,
                "device": result.device,
                "seed": config.seed,
                "n_params": result.n_params,
                "n_train": result.n_train,
                "n_eval": result.n_eval,
                "epochs": result.epochs,
                "train_loss": result.train_loss,
                "top1": scores.top1,
                "top3": scores.top3,
                "top5": scores.top5,
                "f1_weighted": scores.f1_weighted,
                "bbe_hops": scores.bbe_hops,
                "bbe_norm": scores.bbe_norm,
                "wbe_hops": scores.wbe_hops,
                "wbe_norm": scores.wbe_norm,
            }
        ],
    )
    write_csv(tables / "coverage_at_r.csv", coverage_rows)
    dump_json(evidence_dir / "ieee37_loader.json", ieee37_note)
    dump_json(
        out_root / "summary.json",
        {
            "run_id": out_root.name,
            "status": "HARNESS_SMOKE",
            "trained": True,
            "architecture": config.probe.name,
            "chen_table2": False,
            "data_root": str(data_root),
            "device": result.device,
            "seed": config.seed,
            "graph_library": "pyg",
            "batch_size_scenarios": config.batch_size_scenarios,
            "max_nodes": config.smoke.max_nodes,
            "train_feeders": list(config.smoke.train_feeders),
            "eval_feeders": list(config.smoke.eval_feeders),
            "n_params": result.n_params,
            "n_train": result.n_train,
            "n_eval": result.n_eval,
            "epochs": result.epochs,
            "train_loss": result.train_loss,
            "metrics": {
                "top1": scores.top1,
                "top3": scores.top3,
                "top5": scores.top5,
                "f1_weighted": scores.f1_weighted,
                "bbe_hops": scores.bbe_hops,
                "bbe_norm": scores.bbe_norm,
                "wbe_hops": scores.wbe_hops,
                "wbe_norm": scores.wbe_norm,
                "coverage_at_r": {str(key): value for key, value in scores.coverage_at_r.items()},
            },
            "ieee37": ieee37_note,
        },
    )
    torch.save(model.cpu().state_dict(), artifacts / "harness_probe.pt")
    report = "\n".join(
        [
            "# Canvas Step 3 harness smoke",
            "",
            f"Run `{out_root.name}`. Architecture `{config.probe.name}`. Chen Table 2: false.",
            "",
            f"Device `{result.device}`. Seed {config.seed}. Parameters {result.n_params}.",
            f"Train feeders {list(config.smoke.train_feeders)} ({result.n_train} scenarios).",
            f"Eval feeders {list(config.smoke.eval_feeders)} ({result.n_eval} scenarios).",
            f"Train loss (last epoch): {result.train_loss:.4f}.",
            f"Eval Top-1 {scores.top1:.4f}; WBE hops {scores.wbe_hops:.4f}. Not a Table 2 claim.",
            "Hops remain BFS on undirected A. Published D is not used.",
            "",
        ]
    )
    (out_root / "report.md").write_text(report, encoding="utf-8")


def run_from_config(config_path: Path, *, repo_root: Path) -> Path:
    """Execute the smoke and return the report directory."""

    config = load_train_config(config_path, repo_root=repo_root)
    with config.protocol_path.open("r", encoding="utf-8") as handle:
        protocol = yaml.safe_load(handle)
    data_root = require_data_root(config.workspace_root, protocol["data"]["extracted_candidates"])
    started = utc_now()
    run_id = run_id_from(started)
    out_root = config.reports_dir / run_id
    (out_root / "logs").mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_root / "logs" / "train.log")
    logger.info("run_id=%s data_root=%s", run_id, data_root)
    ieee37_note = None
    if "IEEE37" in config.smoke.loader_check_feeders:
        logger.info("IEEE37 loader check")
        ieee37_note = ieee37_loader_note(data_root, config.smoke.max_nodes)
    result, model = run_smoke(config, data_root, logger)
    write_smoke_report(out_root, config, data_root, result, ieee37_note, model)
    logger.info("wrote %s top1=%.4f wbe=%.4f", out_root, result.eval_scores.top1, result.eval_scores.wbe_hops)
    return out_root


CHEN_TABLE2_CITATION = {
    "source": "Chen et al. 2026 Energy and AI Table 2, unseen DISCOp21 SLG",
    "rf_top1": 0.6774,
    "ggnn_top1": 0.4402,
    "rf_wbe": 0.40,
    "ggnn_wbe": 0.19,
    "note": "Citation only unless protocol starts with chen_table2.",
}

CHEN_TABLE2_BY_SPLIT = {
    "unseen_feeder_ggnn": {
        "source": "Chen et al. 2026 Energy and AI Table 2 Row 3, unseen DISCOp21 SLG",
        "ggnn_top1": 0.4402,
        "ggnn_top1_std": 0.0526,
        "ggnn_wbe": 0.19,
        "ggnn_wbe_std": 0.02,
        "rf_top1": 0.6774,
        "rf_wbe": 0.40,
    },
    "size_transfer": {
        "source": "Chen et al. 2026 Energy and AI Table 2 Row 4, unseen EPRIckt24 SLG",
        "ggnn_top1": 0.4581,
        "ggnn_top1_std": 0.0412,
        "ggnn_wbe": 0.17,
        "ggnn_wbe_std": 0.02,
    },
}


def _is_chen_table2(spec: ExperimentSpec) -> bool:
    return spec.protocol.startswith("chen_table2")


def _citation_for(split: str) -> dict[str, Any]:
    return CHEN_TABLE2_BY_SPLIT.get(split, CHEN_TABLE2_CITATION)


def _assert_no_test_leak(feeders: set[str], test_feeders: tuple[str, ...], *, where: str) -> None:
    leaked = feeders & set(test_feeders)
    if leaked:
        raise ValueError(f"{where} contains held-out test feeders {sorted(leaked)}")


@dataclass(frozen=True)
class ExperimentResult:
    """One seed of a B0–B6 run."""

    model_id: str
    yaml_stem: str
    protocol: str
    split: str
    architecture: str
    seed: int
    n_params: int
    train_loss: float | None
    eval_scores: LocalizationScores
    device: str
    n_train: int
    n_eval: int
    epochs: int
    message_steps: int
    negative_ratio: int | None
    n_estimators: int
    n_train_rows: int | None
    val_fraction: float
    selected: dict[str, Any]
    grid_trials: tuple[dict[str, Any], ...]
    train_feeders: tuple[str, ...]
    test_feeders: tuple[str, ...]
    chen_table2: bool
    batch_sizes: dict[str, int]
    per_scenario: tuple[dict[str, Any], ...] = ()
    val_split: str = "scenario"
    val_metrics: dict[str, Any] | None = None


def _scores_payload(scores: LocalizationScores) -> dict[str, Any]:
    return {
        "top1": scores.top1,
        "top3": scores.top3,
        "top5": scores.top5,
        "f1_weighted": scores.f1_weighted,
        "bbe_hops": scores.bbe_hops,
        "bbe_norm": scores.bbe_norm,
        "wbe_hops": scores.wbe_hops,
        "wbe_norm": scores.wbe_norm,
        "coverage_at_r": {str(key): value for key, value in scores.coverage_at_r.items()},
        "n_scenarios": scores.n_scenarios,
    }


def _rf_parameter_count(scorer: Any) -> int:
    return int(sum(tree.tree_.node_count for tree in scorer.classifier.estimators_))


def _is_rf(spec: ExperimentSpec) -> bool:
    return spec.model_id == "b0_random_forest"


def _score_dataset(
    scorer: Any,
    dataset: ScenarioGraphDataset,
    device: torch.device,
    spec: ExperimentSpec,
    *,
    batcher: AdaptiveBatcher | None = None,
) -> LocalizationScores:
    """Score a dataset that already owns hops. Callers must not pass the test feeder during selection.

    RF returns independent P(fault) per node, not a simplex. Locked `score_batch`
    softmaxes those scores (`from_logits=True`); Top-1 is argmax-invariant.
    """

    del spec
    if batcher is not None:
        return evaluate(
            scorer,
            dataset,
            dataset.hops_by_feeder(),
            dataset.diameter_by_feeder(),
            device,
            batcher=batcher,
        )
    return score_graphs(
        scorer,
        dataset,
        dataset.hops_by_feeder(),
        dataset.diameter_by_feeder(),
        device,
        from_logits=True,
    )


def _snapshot_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _make_batcher(config: TrainConfig, message_steps: int) -> AdaptiveBatcher:
    return AdaptiveBatcher(
        max_batch=config.batch_size_scenarios,
        node_slot_budget=config.node_slot_budget,
        message_steps=message_steps,
        eval_multiplier=config.eval_batch_multiplier,
    )


def _train_ggnn(
    model: nn.Module,
    train_data: ScenarioGraphDataset,
    val_data: ScenarioGraphDataset | None,
    *,
    learning_rate: float,
    epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    logger: logging.Logger,
    model_id: str,
    batcher: AdaptiveBatcher,
) -> tuple[nn.Module, float, int]:
    """Train GGNN. Patience watches val loss only. Never sees the test feeder."""

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    last_loss = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    best_val = float("inf")
    stale = 0
    ran = 0
    for epoch in range(epochs):
        order = rng.permutation(len(train_data))
        started = time.perf_counter()
        last_loss = train_one_epoch(
            model,
            train_data,
            optimizer,
            device,
            order=order,
            log_every=50,
            logger=logger,
            batcher=batcher,
            rng=rng,
        )
        elapsed = time.perf_counter() - started
        ms_per_graph = 1000.0 * elapsed / max(len(train_data), 1)
        ran = epoch + 1
        logger.info(
            "%s epoch=%s train_loss=%.4f ms/graph=%.2f batch_sizes=%s",
            model_id,
            ran,
            last_loss,
            ms_per_graph,
            batcher.snapshot(),
        )
        if val_data is None or patience < 1:
            continue
        val_loss = mean_cross_entropy(model, val_data, device, batcher=batcher)
        logger.info("%s epoch=%s val_loss=%.4f", model_id, ran, val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = _snapshot_state(model)
            stale = 0
            continue
        stale += 1
        if stale >= patience:
            logger.info("%s early stop at epoch=%s", model_id, ran)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    return model, last_loss, ran


def _run_grid_cell(
    spec: ExperimentSpec,
    params: dict[str, Any],
    fit_data: ScenarioGraphDataset,
    val_data: ScenarioGraphDataset,
    seed: int,
    device: torch.device,
    logger: logging.Logger,
    config: TrainConfig,
    test_feeders: tuple[str, ...],
) -> TrialResult:
    """Fit one grid cell on train-80 and score val Top-1. Never scores the test feeder."""

    _assert_no_test_leak(val_data.feeders(), test_feeders, where="grid val")
    scorer = build_scorer(spec, seed=seed, overrides=params)
    try:
        if _is_rf(spec):
            rng = np.random.default_rng(seed)
            logger.info("grid RF %s n_train=%s n_jobs=%s", params, len(fit_data), spec.n_jobs)
            scorer.fit(fit_data, rng)
            scores = _score_dataset(scorer, val_data, torch.device("cpu"), spec)
        else:
            local_device = device
            scorer = scorer.to(local_device)
            learning_rate = float(params.get("lr", spec.learning_rate))
            message_steps = int(params.get("T", params.get("message_steps", spec.message_steps)))
            batcher = _make_batcher(config, message_steps)
            logger.info("grid GGNN %s n_train=%s T=%s", params, len(fit_data), message_steps)
            scorer, _loss, _ran = _train_ggnn(
                scorer,
                fit_data,
                None,
                learning_rate=learning_rate,
                epochs=spec.grid_epochs,
                patience=0,
                seed=seed,
                device=local_device,
                logger=logger,
                model_id=spec.model_id,
                batcher=batcher,
            )
            scores = _score_dataset(scorer, val_data, local_device, spec, batcher=batcher)
    except MemoryError as exc:
        logger.warning("grid cell %s skipped MemoryError: %s", params, exc)
        return TrialResult(params_tuple(params), val_top1=float("-inf"), skipped=True, skip_reason="MemoryError")
    finally:
        del scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return TrialResult(params_tuple(params), val_top1=float(scores.top1))


def select_hyperparameters(
    spec: ExperimentSpec,
    fit_data: ScenarioGraphDataset,
    val_data: ScenarioGraphDataset | None,
    seed: int,
    device: torch.device,
    logger: logging.Logger,
    config: TrainConfig,
    test_feeders: tuple[str, ...],
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    """Grid on val Top-1. Raises if val is missing when a grid is configured."""

    if not spec.grid:
        return {}, ()
    if val_data is None:
        raise ValueError("grid search requires val_fraction > 0")
    trials = [
        _run_grid_cell(spec, cell, fit_data, val_data, seed, device, logger, config, test_feeders)
        for cell in grid_cells(spec.grid)
    ]
    best = select_best_trial(trials)
    logger.info("selected %s val_top1=%.4f", dict(best.params), best.val_top1)
    return dict(best.params), tuple(trial.as_dict() for trial in trials)


def run_one_experiment(
    config: TrainConfig,
    spec: ExperimentSpec,
    split: SplitSpec,
    logger: logging.Logger,
    *,
    seed: int,
    train_data: ScenarioGraphDataset,
    eval_data: ScenarioGraphDataset,
) -> tuple[ExperimentResult, Any]:
    """Train one seed. Grid and early stop use val only. Test feeder scored once at the end."""

    require_positive_batch_size(config.batch_size_scenarios)
    seed_everything(seed)
    _assert_no_test_leak(train_data.feeders(), split.test_feeders, where="experiment train")
    if spec.structure_only:
        logger.info("control structure_only: electrical channels zeroed in train and test")
        train_data = train_data.with_signal_removed()
        eval_data = eval_data.with_signal_removed()
    if spec.shuffle_labels:
        logger.info("control shuffle_labels: training labels permuted among scenarios (seed %s); test labels stay real", seed)
        train_data = train_data.with_shuffled_targets(seed)
    if spec.val_fraction > 0.0:
        fit_data, val_data = split_train_val(
            train_data,
            fraction=spec.val_fraction,
            seed=seed,
            forbidden_feeders=split.test_feeders,
            mode=spec.val_split,
            val_feeders=spec.val_feeders,
        )
        _assert_no_test_leak(val_data.feeders(), split.test_feeders, where="experiment val")
        logger.info(
            "val_split=%s val_feeders=%s n_fit=%s n_val=%s val feeders=%s",
            spec.val_split, list(spec.val_feeders), len(fit_data), len(val_data), sorted(val_data.feeders()),
        )
    else:
        fit_data, val_data = train_data, None
    device = torch.device("cpu") if _is_rf(spec) else resolve_device(config.device_spec)
    selected, trials = select_hyperparameters(
        spec, fit_data, val_data, seed, device, logger, config, split.test_feeders
    )
    if spec.noise_augment or spec.rank_mode == "deadband":
        from training.robustness import fit_robustness_calibration

        selected.update(fit_robustness_calibration(fit_data, seed=seed, deadband=spec.rank_mode == "deadband"))
        logger.info("Fitted measurement-noise calibration on %s", sorted(fit_data.feeders()))
    final_train = train_data if spec.retrain_full else fit_data
    patience = 0 if spec.retrain_full else spec.patience
    early_val = None if spec.retrain_full else val_data
    scorer = build_scorer(spec, seed=seed, overrides=selected)
    last_loss: float | None
    n_train_rows: int | None
    epochs_ran = spec.epochs
    batch_sizes: dict[str, int] = {}
    gnn_batcher: AdaptiveBatcher | None = None
    if _is_rf(spec):
        rng = np.random.default_rng(seed)
        logger.info("fitting RF n_train=%s negative_ratio=%s selected=%s", len(final_train), spec.negative_ratio, selected)
        scorer.fit(final_train, rng)
        last_loss = None
        n_params = _rf_parameter_count(scorer)
        n_train_rows = int(scorer.n_train_rows)
        logger.info("%s n_params=%s n_train_rows=%s device=%s", spec.model_id, n_params, n_train_rows, device)
    else:
        scorer = scorer.to(device)
        n_params = count_parameters(scorer)
        n_train_rows = None
        learning_rate = float(selected.get("lr", spec.learning_rate))
        message_steps = int(selected.get("T", selected.get("message_steps", spec.message_steps)))
        logger.info("%s n_params=%s device=%s T=%s", spec.model_id, n_params, device, message_steps)
        gnn_batcher = _make_batcher(config, message_steps)
        scorer, last_loss, epochs_ran = _train_ggnn(
            scorer,
            final_train,
            early_val,
            learning_rate=learning_rate,
            epochs=spec.epochs,
            patience=patience,
            seed=seed,
            device=device,
            logger=logger,
            model_id=spec.model_id,
            batcher=gnn_batcher,
        )
        batch_sizes = gnn_batcher.snapshot()
    val_metrics: dict[str, Any] | None = None
    if val_data is not None and not spec.retrain_full:
        # L8: score the selected model on val (train feeders only) so the val-test gap is on record.
        val_scores = _score_dataset(scorer, val_data, device, spec, batcher=None if _is_rf(spec) else gnn_batcher)
        val_metrics = _scores_payload(val_scores)
        logger.info("val %s split=%s top1=%.4f n_val=%s", spec.model_id, spec.val_split, val_scores.top1, len(val_data))
    logger.info("eval %s n_eval=%s device=%s (test feeder, once)", spec.model_id, len(eval_data), device)
    eval_batcher = None if _is_rf(spec) else gnn_batcher
    scores = _score_dataset(scorer, eval_data, device, spec, batcher=eval_batcher)
    per_scenario: tuple[dict[str, Any], ...] = ()
    if eval_batcher is not None:
        per_scenario = tuple(
            per_scenario_rows(scorer, eval_data, eval_data.hops_by_feeder(), device, batcher=eval_batcher)
        )
    n_estimators = int(selected.get("n_estimators", spec.n_estimators))
    message_steps = int(selected.get("T", selected.get("message_steps", spec.message_steps)))
    result = ExperimentResult(
        model_id=spec.model_id,
        yaml_stem=spec.source_path.stem,
        protocol=spec.protocol,
        split=spec.split,
        architecture=spec.model_id,
        seed=seed,
        n_params=n_params,
        train_loss=last_loss,
        eval_scores=scores,
        device=str(device),
        n_train=len(final_train),
        n_eval=len(eval_data),
        epochs=epochs_ran,
        message_steps=message_steps,
        negative_ratio=spec.negative_ratio,
        n_estimators=n_estimators,
        n_train_rows=n_train_rows,
        val_fraction=spec.val_fraction,
        selected=selected,
        grid_trials=trials,
        train_feeders=split.train_feeders,
        test_feeders=split.test_feeders,
        chen_table2=_is_chen_table2(spec),
        batch_sizes=batch_sizes,
        per_scenario=per_scenario,
        val_split=spec.val_split,
        val_metrics=val_metrics,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result, scorer



def write_experiment_child(
    child: Path,
    spec: ExperimentSpec,
    result: ExperimentResult,
    scorer: Any,
    *,
    run_id: str,
) -> None:
    """Write one seed folder under reports/step04_train/<runid>/<yaml_stem>/."""

    tables = child / "tables"
    evidence_dir = child / "evidence"
    artifacts = child / "artifacts"
    for folder in (tables, evidence_dir, artifacts):
        folder.mkdir(parents=True, exist_ok=True)
    scores = result.eval_scores
    ratio = "all" if result.negative_ratio is None else result.negative_ratio
    write_csv(
        tables / "metrics.csv",
        [
            {
                "architecture": result.architecture,
                "chen_table2": result.chen_table2,
                "protocol": result.protocol,
                "split": result.split,
                "seed": result.seed,
                "device": result.device,
                "n_params": result.n_params,
                "n_train": result.n_train,
                "n_eval": result.n_eval,
                "epochs": result.epochs,
                "message_steps": result.message_steps,
                "negative_ratio": ratio,
                "n_train_rows": result.n_train_rows,
                "val_fraction": result.val_fraction,
                "top1": scores.top1,
                "top3": scores.top3,
                "top5": scores.top5,
                "f1_weighted": scores.f1_weighted,
                "bbe_hops": scores.bbe_hops,
                "bbe_norm": scores.bbe_norm,
                "wbe_hops": scores.wbe_hops,
                "wbe_norm": scores.wbe_norm,
            }
        ],
    )
    write_csv(
        tables / "coverage_at_r.csv",
        [{"radius": radius, "coverage": value} for radius, value in sorted(scores.coverage_at_r.items())],
    )
    if result.per_scenario:
        write_csv(tables / "per_scenario.csv", list(result.per_scenario))
    payload = {
        "run_id": run_id,
        "model_id": result.model_id,
        "yaml_stem": result.yaml_stem,
        "status": "STEP4_BASELINE",
        "trained": True,
        "architecture": result.architecture,
        "chen_table2": result.chen_table2,
        "protocol": result.protocol,
        "chen_table2_citation": _citation_for(result.split),
        "batch_sizes": result.batch_sizes,
        "split": result.split,
        "seed": result.seed,
        "device": result.device,
        "n_params": result.n_params,
        "T": result.message_steps,
        "negative_ratio": ratio,
        "n_estimators": result.n_estimators,
        "n_train_rows": result.n_train_rows,
        "val_fraction": result.val_fraction,
        "val_split": result.val_split,
        "val_feeders": list(spec.val_feeders),
        "val_metrics": result.val_metrics,
        "selected": result.selected,
        "grid_trials": list(result.grid_trials),
        "n_train": result.n_train,
        "n_eval": result.n_eval,
        "epochs": result.epochs,
        "train_loss": result.train_loss,
        "train_feeders": list(result.train_feeders),
        "test_feeders": list(result.test_feeders),
        "metrics": _scores_payload(scores),
        "yaml_gaps": _yaml_gaps(spec),
    }
    dump_json(child / "summary.json", payload)
    dump_json(evidence_dir / "split.json", {"train_feeders": list(result.train_feeders), "test_feeders": list(result.test_feeders)})
    (child / "report.md").write_text(_child_report_markdown(result), encoding="utf-8")
    if spec.model_id == "b0_random_forest":
        joblib.dump(scorer.classifier, artifacts / "random_forest.joblib")
    elif isinstance(scorer, nn.Module):
        torch.save(scorer.cpu().state_dict(), artifacts / f"{spec.model_id}.pt")


def _yaml_gaps(spec: ExperimentSpec) -> dict[str, Any]:
    """Hyperparameters the paper does not specify; locked in YAML."""

    return {
        "grid": spec.grid,
        "epochs": spec.epochs,
        "grid_epochs": spec.grid_epochs,
        "patience": spec.patience,
        "retrain_full": spec.retrain_full,
        "val_fraction": spec.val_fraction,
        "val_split": spec.val_split,
        "val_feeders": list(spec.val_feeders),
        "seeds": list(spec.seeds),
        "class_weight": spec.class_weight,
        "max_depth": spec.max_depth,
        "n_estimators_default": spec.n_estimators,
        "n_jobs": spec.n_jobs,
        "negative_ratio": "all" if spec.negative_ratio is None else spec.negative_ratio,
        "ggnn_params_independent_of_T": True,
        "shuffle_labels": spec.shuffle_labels,
        "structure_only": spec.structure_only,
        "max_batch": "configs/train.yaml batch_size_scenarios",
        "node_slot_budget": 160000,
    }


def _child_report_markdown(result: ExperimentResult) -> str:
    scores = result.eval_scores
    ratio = "all nodes" if result.negative_ratio is None else str(result.negative_ratio)
    loss_line = "n/a (sklearn)" if result.train_loss is None else f"{result.train_loss:.4f}"
    return "\n".join(
        [
            f"# {result.yaml_stem} seed {result.seed}",
            "",
            f"Protocol `{result.protocol}`. Split `{result.split}`. Chen Table 2: {result.chen_table2}.",
            f"Device `{result.device}`. Parameters {result.n_params}. T={result.message_steps}.",
            f"negative_ratio={ratio}. val_fraction={result.val_fraction}. selected={result.selected}.",
            f"n_train_rows={result.n_train_rows}. batch_sizes={result.batch_sizes}.",
            f"Train feeders {list(result.train_feeders)} ({result.n_train} scenarios).",
            f"Test feeders {list(result.test_feeders)} ({result.n_eval} scenarios). Test feeders were not in train or val.",
            f"Train loss: {loss_line}.",
            f"Eval Top-1 {scores.top1:.4f}; Top-3 {scores.top3:.4f}; Top-5 {scores.top5:.4f}.",
            f"WBE hops {scores.wbe_hops:.4f}; WBE norm {scores.wbe_norm:.4f} (Chen-comparable WBE is WBE norm).",
            f"BBE hops {scores.bbe_hops:.4f}; BBE norm {scores.bbe_norm:.4f} (Chen-comparable BBE is BBE norm).",
            "Chen Table 2 reference (not a pass/fail gate): Row 3 GGNN Top-1 44.02±5.26%, WBE 0.19±0.02; Row 4 Top-1 45.81±4.12%, WBE 0.17±0.02.",
            "YAML-locked: T grid, 20 epochs, same-feeder adaptive batch, node_slot_budget 160000.",
            "Hops remain BFS on undirected A. Published D is not used. Grid and early stop never saw the test feeder.",
            "",
        ]
    )


def write_model_summary(model_dir: Path, spec: ExperimentSpec, results: list[ExperimentResult], *, run_id: str) -> None:
    """Mean ± std across seeds for one YAML experiment."""

    if not results:
        raise ValueError(f"no seed results for {spec.source_path.stem}")
    aggregated = aggregate_scores([item.eval_scores for item in results])
    first = results[0]
    dump_json(
        model_dir / "summary.json",
        {
            "run_id": run_id,
            "model_id": spec.model_id,
            "yaml_stem": spec.source_path.stem,
            "chen_table2": first.chen_table2,
            "protocol": spec.protocol,
            "chen_table2_citation": _citation_for(spec.split),
            "split": spec.split,
            "seeds": [item.seed for item in results],
            "val_fraction": spec.val_fraction,
            "negative_ratio": "all" if spec.negative_ratio is None else spec.negative_ratio,
            "n_params": first.n_params,
            "selected_per_seed": [
                {
                    "seed": item.seed,
                    "selected": item.selected,
                    "n_train_rows": item.n_train_rows,
                    "T": item.message_steps,
                    "batch_sizes": item.batch_sizes,
                    "epochs": item.epochs,
                    "n_params": item.n_params,
                }
                for item in results
            ],
            "metrics_mean_std": aggregated,
            "yaml_gaps": _yaml_gaps(spec),
        },
    )



def write_combined_report(out_root: Path, config: TrainConfig, data_root: Path, results: list[ExperimentResult]) -> None:
    """Parent runid report with mean±std per YAML experiment."""

    tables = out_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "yaml_stem": item.yaml_stem,
            "architecture": item.architecture,
            "chen_table2": item.chen_table2,
            "protocol": item.protocol,
            "split": item.split,
            "seed": item.seed,
            "device": item.device,
            "n_params": item.n_params,
            "n_train": item.n_train,
            "n_eval": item.n_eval,
            "epochs": item.epochs,
            "T": item.message_steps,
            "negative_ratio": "all" if item.negative_ratio is None else item.negative_ratio,
            "n_train_rows": item.n_train_rows,
            "val_fraction": item.val_fraction,
            "top1": item.eval_scores.top1,
            "top3": item.eval_scores.top3,
            "top5": item.eval_scores.top5,
            "f1_weighted": item.eval_scores.f1_weighted,
            "bbe_hops": item.eval_scores.bbe_hops,
            "bbe_norm": item.eval_scores.bbe_norm,
            "wbe_hops": item.eval_scores.wbe_hops,
            "wbe_norm": item.eval_scores.wbe_norm,
        }
        for item in results
    ]
    write_csv(tables / "b0_b1_metrics.csv", rows)  # name kept: eval/figure_jobs.py reads it
    write_csv(tables / "all_metrics.csv", rows)  # same rows under a name that is true for every model
    grouped: dict[str, list[ExperimentResult]] = {}
    for item in results:
        grouped.setdefault(item.yaml_stem, []).append(item)
    experiments_payload = {
        stem: {
            "model_id": parts[0].model_id,
            "protocol": parts[0].protocol,
            "split": parts[0].split,
            "chen_table2": parts[0].chen_table2,
            "chen_table2_citation": _citation_for(parts[0].split),
            "seeds": [part.seed for part in parts],
            "n_params": parts[0].n_params,
            "metrics_mean_std": aggregate_scores([part.eval_scores for part in parts]),
            "selected_per_seed": [
                {
                    "seed": part.seed,
                    "selected": part.selected,
                    "T": part.message_steps,
                    "batch_sizes": part.batch_sizes,
                    "epochs": part.epochs,
                }
                for part in parts
            ],
        }
        for stem, parts in grouped.items()
    }
    dump_json(
        out_root / "summary.json",
        {
            "run_id": out_root.name,
            "status": "STEP4_CHEN_PROTOCOL",
            "trained": True,
            "data_root": str(data_root),
            "batch_size_scenarios": config.batch_size_scenarios,
            "node_slot_budget": config.node_slot_budget,
            "eval_batch_multiplier": config.eval_batch_multiplier,
            "experiments": experiments_payload,
        },
    )
    lines = [
        "# Chen-protocol GGNN (Table 2 Rows 3–4)",
        "",
        f"Run `{out_root.name}`. Chen Table 2 numbers are citations, not a pass/fail gate.",
        "Seeds 42/123/456. Val grid on an 80/20 scenario split of train feeders. Test feeder scored once after selection.",
        "P4REST T=8/10-epoch GGNN YAML remains `train: false`. This campaign does not train RF.",
        "YAML-locked: GGNN T grid {4,8,16,32}, 20 epochs, patience 3, same-feeder adaptive batch, node_slot_budget 160000.",
        "Chen-comparable BBE/WBE are `bbe_norm` / `wbe_norm` (diameter-normalized hops).",
        "Table 2 Row 3 DISCO21 GGNN: Top-1 44.02±5.26%, WBE 0.19±0.02. Row 4 ckt24: Top-1 45.81±4.12%, WBE 0.17±0.02.",
        "",
    ]
    for stem, parts in grouped.items():
        aggregated = aggregate_scores([part.eval_scores for part in parts])
        citation = _citation_for(parts[0].split)
        lines.extend(
            [
                f"## {stem} (`{parts[0].protocol}`)",
                "",
                f"Split `{parts[0].split}`. Chen Table 2: {parts[0].chen_table2}. Seeds {[part.seed for part in parts]}.",
                f"n_params={parts[0].n_params}. T per seed {[part.message_steps for part in parts]}.",
                f"Top-1 {aggregated['top1']['mean']:.4f} ± {aggregated['top1']['std']:.4f} (citation {citation.get('ggnn_top1', 'n/a')}).",
                f"Top-3 {aggregated['top3']['mean']:.4f} ± {aggregated['top3']['std']:.4f}.",
                f"Top-5 {aggregated['top5']['mean']:.4f} ± {aggregated['top5']['std']:.4f}.",
                f"F1 {aggregated['f1_weighted']['mean']:.4f} ± {aggregated['f1_weighted']['std']:.4f}.",
                f"Chen WBE (wbe_norm) {aggregated['wbe_norm']['mean']:.4f} ± {aggregated['wbe_norm']['std']:.4f} "
                f"(citation {citation.get('ggnn_wbe', 'n/a')}; hops {aggregated['wbe_hops']['mean']:.4f} ± {aggregated['wbe_hops']['std']:.4f}).",
                f"Chen BBE (bbe_norm) {aggregated['bbe_norm']['mean']:.4f} ± {aggregated['bbe_norm']['std']:.4f} "
                f"(hops {aggregated['bbe_hops']['mean']:.4f} ± {aggregated['bbe_hops']['std']:.4f}).",
                "",
            ]
        )
    (out_root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_experiments_from_config(
    config_path: Path,
    *,
    repo_root: Path,
    experiment_paths: list[Path] | None = None,
    experiments_dir: Path | None = None,
    include_disabled: bool = False,
) -> Path:
    """Train runnable experiments into one parent runid with per-YAML, per-seed children."""

    config = load_train_config(config_path, repo_root=repo_root)
    with config.protocol_path.open("r", encoding="utf-8") as handle:
        protocol = yaml.safe_load(handle)
    data_root = require_data_root(config.workspace_root, protocol["data"]["extracted_candidates"])
    specs: list[ExperimentSpec] = []
    if experiments_dir is not None:
        specs.extend(load_experiments_dir(experiments_dir))
    if experiment_paths:
        specs.extend(load_experiment(path) for path in experiment_paths)
    runnable = select_runnable_experiments(specs, include_disabled=include_disabled)
    started = utc_now()
    run_id = run_id_from(started)
    out_root = config.reports_dir / run_id
    (out_root / "logs").mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_root / "logs" / "train.log")
    logger.info(
        "run_id=%s data_root=%s models=%s",
        run_id,
        data_root,
        [item.source_path.stem for item in runnable],
    )
    results: list[ExperimentResult] = []
    for spec in runnable:
        logger.info("start %s stem=%s split=%s seeds=%s", spec.model_id, spec.source_path.stem, spec.split, list(spec.seeds))
        split = split_spec_by_name(protocol, spec.split)
        train_data = ScenarioGraphDataset(data_root, split, role="train")
        eval_data = ScenarioGraphDataset(data_root, split, role="test")
        _assert_no_test_leak(train_data.feeders(), split.test_feeders, where="loaded train")
        _assert_no_test_leak(eval_data.feeders() - set(split.test_feeders), split.test_feeders, where="loaded eval extras")
        model_dir = out_root / spec.source_path.stem
        seed_results: list[ExperimentResult] = []
        for seed in spec.seeds:
            result, scorer = run_one_experiment(
                config,
                spec,
                split,
                logger,
                seed=seed,
                train_data=train_data,
                eval_data=eval_data,
            )
            child = model_dir / f"seed_{seed}"
            write_experiment_child(child, spec, result, scorer, run_id=run_id)
            seed_results.append(result)
            results.append(result)
            del scorer
            gc.collect()
            logger.info(
                "wrote %s top1=%.4f wbe_hops=%.4f wbe_norm=%.4f",
                child,
                result.eval_scores.top1,
                result.eval_scores.wbe_hops,
                result.eval_scores.wbe_norm,
            )
        write_model_summary(model_dir, spec, seed_results, run_id=run_id)
        del train_data, eval_data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_combined_report(out_root, config, data_root, results)
    return out_root

