"""Benchmark the published PeerGNN and f43 checkpoint configurations at batch size 1."""

import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import scipy
import torch
import torch_geometric
import yaml

from run_paper_noise import (
    CONFIGS, REPORTS, ROOT, add_measurement_noise, gaussian_noise, load_trained_model, noise_rms,
)
from score_peer_expert_fusion import FusionSource

from data.graphs import as_undirected_binary, load_adjacency_matrix
from data.loaders import load_scenario_batch
from data.paths import adjacency_relative, require_data_root, resolve_release_file
from models.proposed.peer_snapshot_denoise import has_estimable_tail
from training.graphs_pyg import edge_index_from_undirected


BASELINES = {"GraphSAGE f43": "GraphSAGE f43", "GATv2 f43": "GAT f43"}
MODEL_NAMES = ("PeerGNN Linear adjusted", "PeerGNN fusion", *BASELINES)
GROUPS = ["row", "feeder", "nodes", "directed_edges", "model", "device", "condition", "scope"]
OPTIMIZATIONS = ("sobol", "projection", "shared")


def load_models(row, seed, catalog, selected=MODEL_NAMES):
    models = {}
    sources = {}
    if any(name.startswith("PeerGNN") for name in selected):
        fusion = FusionSource(row, seed)
        fusion.load(torch.device("cpu"))
        if "PeerGNN Linear adjusted" in selected:
            models["PeerGNN Linear adjusted"] = fusion.model.adjusted
            sources["PeerGNN Linear adjusted"] = [str(fusion.summary.relative_to(ROOT))]
        if "PeerGNN fusion" in selected:
            models["PeerGNN fusion"] = fusion.model
            sources["PeerGNN fusion"] = [str(summary.relative_to(ROOT)) for summary, _ in fusion.specs]
    for name, label in BASELINES.items():
        if name not in selected:
            continue
        entry, = catalog.loc[(catalog.row == row) & (catalog.seed == seed) &
                             (catalog.model == label)].itertuples()
        summary = ROOT / entry.source.replace("\\", "/")
        model = load_trained_model(summary.parents[2], summary.parents[1].name, seed, CONFIGS).scorer
        assert sum(parameter.numel() for parameter in model.parameters()) == entry.n_params
        models[name] = model
        sources[name] = [entry.source]
    return models, sources


def cohort_snapshots(row, size):
    cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text(encoding="utf-8"))
    protocol = yaml.safe_load((ROOT / "configs/protocol.yaml").read_text(encoding="utf-8"))
    data_root = require_data_root(ROOT, protocol["data"]["extracted_candidates"])
    feeder = cohort["feeder"]
    batch = load_scenario_batch(data_root, feeder, cohort["fault"])
    adjacency = load_adjacency_matrix(resolve_release_file(data_root, adjacency_relative(feeder)))
    edges = edge_index_from_undirected(as_undirected_binary(adjacency))
    assert adjacency.shape == (batch.n_nodes, batch.n_nodes)
    all_ids = np.asarray(cohort["indices"])
    assert all_ids.min() >= 0 and all_ids.max() < batch.n_scenarios
    ids = np.random.default_rng([1701, row]).choice(all_ids, size=min(size, len(all_ids)), replace=False)
    clean = torch.tensor(batch.features[ids], dtype=torch.float32)
    rms = noise_rms(SimpleNamespace(batch=batch), all_ids, torch.device("cpu"))
    noise_seed = cohort["noise_seeds"][0]
    draws = torch.from_numpy(np.concatenate([
        gaussian_noise((1, batch.n_nodes, 8), seed=noise_seed,
                       feeder_index=int(batch.feeder_index[0]), start=int(case))
        for case in ids
    ]))
    snapshots = {"clean": clean}
    for level in cohort["snr_db"]:
        snapshots[f"{level} dB"] = add_measurement_noise(clean, draws, rms * 10 ** (-level / 20))
    return cohort, ids, batch.targets[ids], edges, snapshots


def measure(model, inputs, edges, order, device, scope, saved_logits=None):
    device_forward = scope == "forward"
    synchronize = torch.cuda.synchronize if device.type == "cuda" else None
    if synchronize is not None:
        synchronize(device)
    results = []
    for index in order:
        x = inputs[index]
        start = perf_counter_ns()
        if device_forward:
            model.encode(x, edges)
            if synchronize is not None:
                synchronize(device)
            prediction = None
        else:
            logits = model.encode(x.to(device), edges)
            prediction = int(logits.argmax().item())
        elapsed_ms = (perf_counter_ns() - start) / 1e6
        if saved_logits is not None:
            saved_logits[index] = logits.cpu().numpy()
        results.append((int(index), elapsed_ms, prediction))
    return results


def profile_forward(model, snapshot, edges):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as profile:
        model.encode(snapshot, edges)
    return {event.key: event.flops for event in profile.key_averages() if event.flops > 0}


def cpu_name():
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def restrict_optimizations(archive, enabled):
    """Restore the other methods only in this benchmark process for ablation."""
    from models.proposed.contrast_gnn import ContrastGnn, RelationalLayer
    from models.proposed.peer_expert_fusion import PeerExpertFusion
    from models.proposed.peer_noise_inference import PeerNoiseInference

    methods = {
        "sobol": ("peer_noise_inference", [(PeerNoiseInference, "_expected_type_z")]),
        "projection": ("contrast_gnn", [(RelationalLayer, "forward")]),
        "shared": ("peer_expert_fusion", [(PeerExpertFusion, "encode")]),
    }
    with ZipFile(archive) as baseline:
        for name, (module, targets) in methods.items():
            if name in enabled:
                continue
            path = f"models/proposed/{module}.py"
            namespace = {"__name__": f"latency_reference_{module}"}
            exec(compile(baseline.read(path), path, "exec"), namespace)
            for cls, method in targets:
                setattr(cls, method, getattr(namespace[cls.__name__], method))
        if "shared" not in enabled:
            path = "models/proposed/contrast_gnn.py"
            namespace = {"__name__": "latency_reference_contrast_gnn"}
            exec(compile(baseline.read(path), path, "exec"), namespace)
            ContrastGnn._hidden = namespace["ContrastGnn"]._hidden


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", nargs="+", type=int, choices=[3, 9], default=[3, 9])
    parser.add_argument("--seeds", nargs="+", type=int, choices=[42, 123, 456], default=[42, 123, 456])
    parser.add_argument("--snapshots", type=int, default=64)
    parser.add_argument("--forward-snapshots", type=int, default=32,
                        help="Use this many of the sampled snapshots for the separate forward timing.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    parser.add_argument("--conditions", nargs="+", choices=["clean", "40 dB", "30 dB", "20 dB"])
    parser.add_argument("--profile-flops", action="store_true")
    logits_args = parser.add_mutually_exclusive_group()
    logits_args.add_argument("--save-logits", action="store_true", help="Write FP32 reference logits to the output directory.")
    logits_args.add_argument("--check-logits", type=Path, help="Compare with a previous run's logits.npz.")
    parser.add_argument("--reference-archive", type=Path, help="Baseline source archive for isolating optimizations.")
    parser.add_argument("--enable-optimizations", nargs="*", choices=OPTIMIZATIONS,
                        help="With --reference-archive, enable only these optimizations. An empty list runs the baseline.")
    args = parser.parse_args()
    if min(args.snapshots, args.forward_snapshots, args.repeats, args.warmup, args.threads) < 1:
        parser.error("snapshot, repeat, warm-up and thread counts must be positive")
    if (args.reference_archive is None) != (args.enable_optimizations is None):
        parser.error("--reference-archive and --enable-optimizations must be supplied together")
    if args.reference_archive is not None:
        restrict_optimizations(args.reference_archive, args.enable_optimizations)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    catalog = pd.read_csv(REPORTS / "current_comparison/all_by_seed.csv")
    rows = []
    parameters = []
    sampled_cohorts = {}
    saved = {}
    reference = np.load(args.check_logits) if args.check_logits else None
    max_abs_difference = 0.0
    compared = 0
    peak_memory = []
    for row in args.rows:
        cohort, ids, targets, edges, snapshots = cohort_snapshots(row, args.snapshots)
        layout = dict(row=row, feeder=cohort["feeder"], nodes=snapshots["clean"].shape[1],
                      directed_edges=edges.shape[1])
        tails = {label: has_estimable_tail(x.numpy()) for label, x in snapshots.items()}
        sampled_cohorts[row] = dict(fault=cohort["fault"], snapshot_ids=ids.tolist(),
                                    noise_seed=cohort["noise_seeds"][0])
        for seed in args.seeds:
            models, sources = load_models(row, seed, catalog, args.models)
            for device_name in args.devices:
                device = torch.device(device_name)
                device_edges = edges.to(device)
                for model in models.values():
                    model.to(device).eval()
                for condition, cpu_inputs in snapshots.items():
                    if args.conditions and condition not in args.conditions:
                        continue
                    resident = cpu_inputs.to(device)
                    for model in models.values():
                        logits = model.encode(resident[0], device_edges)
                        assert logits.shape == (layout["nodes"],) and logits.isfinite().all()
                        torch.testing.assert_close(logits, model.encode(resident[:1], device_edges)[0])
                    order_rng = np.random.default_rng([row, seed, 1701])
                    for repeat in range(args.repeats):
                        order = order_rng.permutation(len(ids))
                        jobs = [(name, scope) for name in models for scope in ("forward", "snapshot_to_top1")]
                        for job in order_rng.permutation(len(jobs)):
                            name, scope = jobs[job]
                            model = models[name]
                            inputs = resident if scope == "forward" else cpu_inputs
                            scope_order = order[order < args.forward_snapshots] if scope == "forward" else order
                            warmup = np.resize(scope_order, args.warmup)
                            measure(model, inputs, device_edges, warmup, device, scope)
                            capture = (args.save_logits or reference is not None) and scope == "snapshot_to_top1" and repeat == 0
                            logits = np.empty((len(ids), layout["nodes"]), dtype=np.float32) if capture else None
                            if device_name == "cuda":
                                before = torch.cuda.memory_allocated(device)
                                torch.cuda.reset_peak_memory_stats(device)
                            measured = measure(model, inputs, device_edges, scope_order, device, scope, logits)
                            if device_name == "cuda":
                                peak_memory.append(dict(**layout, seed=seed, model=name, scope=scope,
                                                        condition=condition, repeat=repeat,
                                                        extra_bytes=torch.cuda.max_memory_allocated(device) - before))
                            if capture:
                                key = f"{row}/{seed}/{device_name}/{condition}/{name}"
                                if args.save_logits:
                                    saved[key] = logits
                                    saved[f"{key}/snapshot_ids"] = ids
                                else:
                                    np.testing.assert_array_equal(ids, reference[f"{key}/snapshot_ids"])
                                    expected = reference[key]
                                    np.testing.assert_allclose(logits, expected, rtol=1e-4, atol=1e-5, err_msg=key)
                                    np.testing.assert_array_equal(logits.argmax(axis=1), expected.argmax(axis=1), err_msg=key)
                                    max_abs_difference = max(max_abs_difference, float(np.max(np.abs(logits - expected))))
                                    compared += len(ids)
                            rows.extend(dict(**layout, seed=seed, device=device_name, model=name,
                                             condition=condition, scope=scope, repeat=repeat,
                                             snapshot=int(ids[i]), target=int(targets[i]),
                                             denoise_route=bool(tails[condition][i]), ms=ms, top1_node=prediction)
                                        for i, ms, prediction in measured)
                print(f"row {row} | {layout['feeder']} | {seed} | {device_name} done", flush=True)
            for name, model in models.items():
                model.to("cpu")
                scope = dict(**layout, seed=seed, model=name, checkpoints=sources[name],
                             parameters=sum(p.numel() for p in model.parameters()))
                if args.profile_flops:
                    scope["profiled_aten_flops"] = {}
                    profiled_routes = {}
                    for label, inputs in snapshots.items():
                        routes = tails[label] if name.startswith("PeerGNN") else np.zeros(len(inputs), dtype=bool)
                        measured = {}
                        for route in np.unique(routes):
                            key = str(bool(route))
                            if key not in profiled_routes:
                                index = int(np.flatnonzero(routes == route)[0])
                                profiled_routes[key] = profile_forward(model, inputs[index], edges)
                            measured[key] = profiled_routes[key]
                        scope["profiled_aten_flops"][label] = measured
                parameters.append(scope)
    samples = pd.DataFrame(rows)
    predictions = samples.dropna(subset=["top1_node"])
    identity = ["row", "model", "seed", "device", "condition", "snapshot"]
    if not (predictions.groupby(identity).top1_node.nunique() == 1).all():
        raise ValueError("Top-1 changed across repeats for the same input, checkpoint and device")
    summary = samples.groupby(GROUPS, sort=False).agg(
        n=("ms", "size"), p50_ms=("ms", "median"), p95_ms=("ms", lambda x: x.quantile(.95)),
        denoise_route_fraction=("denoise_route", "mean"),
    ).reset_index()
    metadata = dict(settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "out"},
                    cohorts=sampled_cohorts,
                    python=platform.python_version(), os=platform.platform(), cpu=cpu_name(),
                    logical_cpu_count=os.cpu_count(), gpu=torch.cuda.get_device_name() if "cuda" in args.devices else None,
                    torch=torch.__version__, cuda=torch.version.cuda, scipy=scipy.__version__,
                    torch_geometric=torch_geometric.__version__, cases=parameters,
                    peak_cuda_extra_bytes=peak_memory, compared_logits=compared, max_abs_logit_difference=max_abs_difference)
    args.out.mkdir(parents=True, exist_ok=True)
    samples.to_csv(args.out / "samples.csv.gz", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    if args.save_logits:
        np.savez_compressed(args.out / "logits.npz", **saved)
    if reference is not None:
        reference.close()
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
