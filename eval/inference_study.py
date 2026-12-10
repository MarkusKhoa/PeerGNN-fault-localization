"""Inference latency and paired noise evaluation on two held-out SLG feeders."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
import torch_geometric

from data.measurement_noise import add_measurement_noise, gaussian_noise
from eval.inference_study_report import write_factorial_effects, write_latency_report, write_noise_report
from eval.rescore import TrainedModel, check_against_summary, load_test_dataset, load_trained_model
from metrics.localization import best_guess_hops
from models.proposed.contrast_gnn import CONTRAST_NAMES, TYPE_CHANNEL, contrast_quantities, scenario_rank
from training.batching import adaptive_batch_size
from training.dataset import FeederCache
from training.device import resolve_device
from training.robustness import VARIANTS

LOG = logging.getLogger(__name__)
TRAIN_SEEDS = (42, 123, 456)
NOISE_SEEDS = (2026, 2027, 2028)
NOISE_LEVELS = (40, 30, 20)
FEEDER_SPLITS = {"DISCOp21": "unseen_feeder", "EPRIckt24": "size_transfer"}
CHANNELS = ("I_mag", "I_angle", "V_mag", "V_angle")
ELECTRICAL_CHANNELS = tuple(f"{state}_{channel}" for state in ("fault", "prefault") for channel in CHANNELS)
SNR_TOLERANCE_DB = 0.5


@dataclass(frozen=True)
class Source:
    model: str
    run_id: str
    experiment: str


SOURCES = (
    Source("PeerGNN no-depth", "20261121T035737Z", "contrast_gnn_nodepth_4feeders"),
    Source("PeerGNN no-edge", "20261105T205708Z", "contrast_gnn_noedge_4feeders"),
    Source("GAT raw9", "20261111T053758Z", "b3_chen_gat_4feeders"),
    Source("GAT f43", "20261112T042723Z", "b3_chen_gat_f43_4feeders"),
    Source("GraphSAGE f43", "20261112T042649Z", "b4_chen_sage_f43_4feeders"),
)


def cpu_model() -> str:
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
        except OSError:
            pass
    return platform.processor()


def study_sources(robustness_run: Path | None) -> tuple[Source, ...]:
    if robustness_run is None:
        return SOURCES
    return tuple(Source(label, robustness_run.parent.name, stem) for stem, label in VARIANTS.items())


def load_checkpoints(
    workspace: Path, seeds: tuple[int, ...], robustness_run: Path | None = None,
) -> list[tuple[str, TrainedModel]]:
    reports = workspace / "reports" / "step04_train"
    experiments = workspace / "configs" / "experiments"
    if robustness_run is not None:
        experiments = robustness_run / "configs"
    checkpoints = []
    for source in study_sources(robustness_run):
        for seed in seeds:
            run = robustness_run if robustness_run is not None else reports / source.run_id
            split_path = run / source.experiment / f"seed_{seed}" / "evidence" / "split.json"
            split = json.loads(split_path.read_text(encoding="utf-8"))
            if set(FEEDER_SPLITS) & set(split["train_feeders"]):
                raise ValueError(f"Evaluation feeder appears in training for {split_path}")
            checkpoints.append((source.model, load_trained_model(run, source.experiment, seed, experiments)))
    return checkpoints


@torch.inference_mode()
def benchmark_latency(
    checkpoints: list[tuple[str, TrainedModel]], cache: FeederCache, *, smoke: bool
) -> tuple[list[dict], list[dict]]:
    warmup, repeats = (2, 8) if smoke else (50, 500)
    batch = cache.batch
    indices = np.random.default_rng(42).permutation(batch.n_scenarios)[: warmup + repeats]
    if len(indices) != warmup + repeats:
        raise ValueError(f"{batch.feeder} needs at least {warmup + repeats} scenarios to benchmark")
    inputs = torch.as_tensor(batch.features[indices], dtype=torch.float32).unbind(0)
    edge_index = cache.edge_index
    timings, profiles = [], []
    for name, model in checkpoints:
        scorer = model.scorer.to("cpu").eval()
        metadata = {
            "feeder": batch.feeder, "n_nodes": batch.n_nodes,
            "n_edges": edge_index.shape[1] // 2, "model": name, "training_seed": model.seed,
            "graph_layers": len(getattr(scorer, "layers", getattr(scorer, "convs", ()))),
        }
        for features in inputs[:warmup]:
            scorer.encode(features, edge_index).topk(5)
        for index, features in zip(indices[warmup:], inputs[warmup:]):
            start = perf_counter_ns()
            scorer.encode(features, edge_index).topk(5)
            elapsed_ms = (perf_counter_ns() - start) / 1_000_000
            timings.append({**metadata, "scenario_index": int(index), "latency_ms": elapsed_ms})
        if model.seed == TRAIN_SEEDS[0]:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as profile:
                scorer.encode(inputs[warmup], edge_index).topk(5)
            counted = {event.key: int(event.flops) for event in profile.key_averages() if event.flops}
            profiles.append({
                **metadata, "scenario_index": int(indices[warmup]),
                "parameters": sum(parameter.numel() for parameter in scorer.parameters()),
                "profiled_flops": sum(counted.values()), "counted_ops": json.dumps(counted, sort_keys=True),
            })
        LOG.info("Latency finished for %s / %s / seed %d", batch.feeder, name, model.seed)
    return timings, profiles


def _score_chunk(
    checkpoints: list[tuple[str, TrainedModel]],
    cache: FeederCache,
    edge_index: torch.Tensor,
    channel_rms: torch.Tensor,
    start: int,
    stop: int,
    snr_db: int | None,
    noise_seed: int | None,
    rank_widths: tuple[torch.Tensor | None, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    device = edge_index.device
    batch = cache.batch
    clean = torch.as_tensor(batch.features[start:stop], dtype=torch.float32, device=device)
    targets = torch.as_tensor(batch.targets[start:stop], device=device)
    features = clean
    noise_squares = delta_squares = None
    if snr_db is not None:
        draws = gaussian_noise(
            (*clean.shape[:2], TYPE_CHANNEL),
            seed=int(noise_seed), feeder_index=int(batch.feeder_index[0]), start=start,
        )
        sigma = channel_rms * 10.0 ** (-snr_db / 20.0)
        features = add_measurement_noise(clean, torch.from_numpy(draws).to(device), sigma)
        actual_noise = features[..., :TYPE_CHANNEL] - clean[..., :TYPE_CHANNEL]
        noise_squares = actual_noise.square().sum(dim=(0, 1), dtype=torch.float64)
        delta_error = actual_noise[..., :4] - actual_noise[..., 4:8]
        delta_squares = delta_error.square().sum(dim=(0, 1), dtype=torch.float64)
    quantities = contrast_quantities(features)
    case_indices = torch.arange(stop - start, device=device)
    ranks = torch.stack([scenario_rank(quantities, widths)[case_indices, targets] for widths in rank_widths])
    predictions = torch.stack([
        model.scorer.encode(features, edge_index).argmax(dim=1) for _, model in checkpoints
    ])
    if noise_squares is None:
        return predictions.cpu().numpy(), ranks.cpu().numpy(), None, None
    return predictions.cpu().numpy(), ranks.cpu().numpy(), noise_squares.cpu().numpy(), delta_squares.cpu().numpy()


def _score_condition(
    checkpoints: list[tuple[str, TrainedModel]],
    cache: FeederCache,
    device: torch.device,
    n_scenarios: int,
    channel_rms: torch.Tensor,
    snr_db: int | None,
    noise_seed: int | None,
    rank_widths: tuple[torch.Tensor | None, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    batch = cache.batch
    edge_index = cache.edge_index.to(device)
    width = adaptive_batch_size(
        batch.n_nodes, 1, max_batch=256, node_slot_budget=400_000, training=False, eval_multiplier=1,
    )
    predictions = np.empty((len(checkpoints), n_scenarios), dtype=np.int32)
    ranks = np.empty((len(rank_widths), n_scenarios, len(CONTRAST_NAMES)), dtype=np.float32)
    noise_squares = np.zeros(TYPE_CHANNEL, dtype=np.float64)
    delta_squares = np.zeros(len(CHANNELS), dtype=np.float64)
    start = 0
    while start < n_scenarios:
        stop = min(start + width, n_scenarios)
        try:
            preds, pct, noise, delta = _score_chunk(
                checkpoints, cache, edge_index, channel_rms, start, stop, snr_db, noise_seed, rank_widths,
            )
        except torch.OutOfMemoryError:
            if device.type != "cuda" or width == 1:
                raise
        else:
            predictions[:, start:stop], ranks[:, start:stop] = preds, pct
            if noise is not None:
                noise_squares += noise
                delta_squares += delta
            start = stop
            continue
        width = max(1, width // 2)
        torch.cuda.empty_cache()
        LOG.warning("Reduced noise evaluation batch to %d for %s", width, batch.feeder)
    return predictions, ranks, noise_squares, delta_squares


def _noise_diagnostics(
    feeder: str, snr_db: int, noise_seed: int, signal_squares: np.ndarray, noise_squares: np.ndarray,
    delta_squares: np.ndarray, n_values: int, *, smoke: bool,
) -> list[dict]:
    context = {"feeder": feeder, "snr_db": snr_db, "noise_seed": noise_seed}
    valid = signal_squares > 0
    measured = np.full(TYPE_CHANNEL, np.nan)
    measured[valid] = 10.0 * np.log10(signal_squares[valid] / noise_squares[valid])
    if not smoke and np.any(np.abs(measured[valid] - snr_db) > SNR_TOLERANCE_DB):
        raise RuntimeError(f"{feeder} seed {noise_seed} measured SNR {measured} differs from {snr_db} dB")
    rows = [
        {**context, "quantity": channel, "metric": "measured_snr_db", "value": value}
        for channel, value in zip(ELECTRICAL_CHANNELS, measured)
    ]
    rows.extend(
        {**context, "quantity": channel, "metric": "fault_minus_prefault_rmse", "value": value}
        for channel, value in zip(CHANNELS, np.sqrt(delta_squares / n_values))
    )
    return rows


def _rank_diagnostics(context: dict, rank_shift: np.ndarray) -> list[dict]:
    rows = []
    for percentile in (50, 90):
        rows.extend(
            {**context, "quantity": name, "metric": f"rank_shift_p{percentile}_pp", "value": value}
            for name, value in zip(CONTRAST_NAMES, np.percentile(rank_shift, percentile, axis=0) * 100.0)
        )
    return rows


@torch.inference_mode()
def evaluate_noise(
    checkpoints: list[tuple[str, TrainedModel]], cache: FeederCache, device: torch.device, out: Path, *,
    smoke: bool, per_variant_ranks: bool = False,
) -> tuple[list[dict], list[dict]]:
    batch = cache.batch
    n_scenarios = min(8, batch.n_scenarios) if smoke else batch.n_scenarios
    n_values = n_scenarios * batch.n_nodes
    electrical = batch.features[:n_scenarios, :, :TYPE_CHANNEL]
    signal_squares = np.einsum("bni,bni->i", electrical, electrical, dtype=np.float64)
    channel_rms = torch.as_tensor(np.sqrt(signal_squares / n_values), device=device, dtype=torch.float32)
    targets = batch.targets[:n_scenarios]
    archive = {
        "targets": targets, "models": np.array([name for name, _ in checkpoints]),
        "training_seeds": np.array([model.seed for _, model in checkpoints]),
    }
    for _, model in checkpoints:
        model.scorer.to(device).eval()

    profiles = [tuple(model.selected["rank_deadband"]) if "rank_deadband" in model.selected else None
                for _, model in checkpoints] if per_variant_ranks else [None]
    unique_profiles = list(dict.fromkeys(profiles))
    rank_widths = tuple(None if widths is None else channel_rms.new_tensor(widths) for widths in unique_profiles)
    rank_indices = [unique_profiles.index(widths) for widths in profiles]
    levels = (30,) if smoke else NOISE_LEVELS
    noise_seeds = NOISE_SEEDS[:1] if smoke else NOISE_SEEDS
    conditions = [(None, None), *((level, seed) for level in levels for seed in noise_seeds)]
    scores, diagnostics = [], []
    clean_top1, clean_ranks = None, None
    for level, seed in conditions:
        preds, ranks, noise_squares, delta_squares = _score_condition(
            checkpoints, cache, device, n_scenarios, channel_rms, level, seed, rank_widths,
        )
        key = "clean" if level is None else f"snr{level}_seed{seed}"
        archive[key] = preds
        correct = preds == targets
        top1 = correct.mean(axis=1)
        bbe = best_guess_hops(preds, targets, cache.graph.hops).mean(axis=1)
        if level is None:
            clean_top1, clean_ranks = top1, ranks
            if batch.feeder == "DISCOp21" and not smoke:
                for (_, model), hits in zip(checkpoints, correct):
                    check_against_summary([{"top1": int(hit)} for hit in hits], model)
        else:
            diagnostics.extend(_noise_diagnostics(
                batch.feeder, level, seed, signal_squares, noise_squares, delta_squares, n_values, smoke=smoke,
            ))
            context = {"feeder": batch.feeder, "snr_db": level, "noise_seed": seed}
            shifts = np.abs(ranks - clean_ranks)
            if per_variant_ranks:
                for (name, model), index in zip(checkpoints, rank_indices):
                    diagnostics.extend(_rank_diagnostics({**context, "model": name, "training_seed": model.seed}, shifts[index]))
            else:
                diagnostics.extend(_rank_diagnostics(context, shifts[0]))
        for (name, model), accuracy, error, clean in zip(checkpoints, top1, bbe, clean_top1):
            scores.append({
                "feeder": batch.feeder, "model": name, "training_seed": model.seed,
                "condition": "clean" if level is None else str(level), "noise_seed": seed,
                "n_scenarios": n_scenarios, "top1": accuracy, "top1_drop_pp": 100.0 * (clean - accuracy),
                "bbe_hops": error,
            })
        LOG.info("Noise evaluation finished for %s / %s (%d scenarios)", batch.feeder, key, n_scenarios)
    np.savez_compressed(out / f"predictions_{batch.feeder}.npz", **archive)
    return scores, diagnostics


def run_inference_study(
    workspace: Path, out: Path, *, mode: str, smoke: bool, robustness_run: Path | None = None,
) -> None:
    seeds = TRAIN_SEEDS[:1] if smoke else TRAIN_SEEDS
    do_latency = mode in {"all", "latency"}
    do_noise = mode in {"all", "noise"}
    device = resolve_device("cuda") if do_noise else None
    cpu_threads = torch.get_num_threads()
    checkpoints = load_checkpoints(workspace, seeds, robustness_run)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "mode": mode, "smoke": smoke, "training_seeds": seeds,
        "sources": [asdict(source) for source in study_sources(robustness_run)], "test_splits": FEEDER_SPLITS, "fault_type": "SLG",
        "platform": platform.platform(), "cpu": cpu_model(), "python": platform.python_version(),
        "pytorch": torch.__version__, "pyg": torch_geometric.__version__, "numpy": np.__version__,
        "cuda": torch.version.cuda, "noise_device": torch.cuda.get_device_name(device) if do_noise else None,
        "latency_cpu_threads": 1, "latency_dtype": "float32", "latency_batch_size": 1,
        "latency_warmup": 2 if smoke else 50, "latency_repeats": 8 if smoke else 500,
        "noise_levels_db": (30,) if smoke else NOISE_LEVELS, "noise_seeds": NOISE_SEEDS[:1] if smoke else NOISE_SEEDS,
        "snr_tolerance_db": SNR_TOLERANCE_DB,
    }
    if robustness_run is not None:
        manifest["robustness_training_run"] = str(robustness_run.resolve())
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    timings, profiles, scores, diagnostics = [], [], [], []
    matmul_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for feeder, split in FEEDER_SPLITS.items():
            LOG.info("Loading %s SLG from %s", feeder, split)
            dataset, _ = load_test_dataset(workspace, split)
            cache = dataset.feeder_cache(feeder, "SLG")
            if do_latency:
                torch.set_num_threads(1)
                try:
                    feeder_timings, feeder_profiles = benchmark_latency(checkpoints, cache, smoke=smoke)
                finally:
                    torch.set_num_threads(cpu_threads)
                timings.extend(feeder_timings)
                profiles.extend(feeder_profiles)
                write_latency_report(out, timings, profiles)
            if do_noise:
                feeder_scores, feeder_diagnostics = evaluate_noise(
                    checkpoints, cache, device, out, smoke=smoke, per_variant_ranks=robustness_run is not None,
                )
                scores.extend(feeder_scores)
                diagnostics.extend(feeder_diagnostics)
                pd.DataFrame(scores).astype({"noise_seed": "Int64"}).to_csv(out / "noise_runs.csv", index=False)
                pd.DataFrame(diagnostics).to_csv(out / "noise_diagnostics.csv", index=False)
            del cache, dataset
        if do_noise:
            table = pd.DataFrame(scores)
            write_noise_report(out, table, smoke=smoke)
            if robustness_run is not None:
                write_factorial_effects(out, table, tuple(VARIANTS.values()))
    except Exception:
        manifest["status"] = "failed"
        raise
    else:
        manifest["status"] = "complete"
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
