"""Benchmark checkpoint accuracy and single-snapshot latency under common runtime conditions."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from torch_geometric.utils import add_self_loops, remove_self_loops

from benchmark_peer_latency import CONFIGS, REPORTS, ROOT, cohort_snapshots, cpu_name, load_trained_model
from benchmark_peer_runtime import evaluate
from score_peer_expert_fusion import FusionSource


BASELINES = {"GGNN f43": "GGNN f43", "GraphSAGE f43": "GraphSAGE f43", "GATv2 f43": "GAT f43"}
PEER = "PeerGNN fusion"
GROUPS = ["row", "feeder", "nodes", "device", "threads", "mode", "model", "condition"]


def load_baselines(catalog, row, seed, device):
    models, sources = {}, {}
    for name, label in BASELINES.items():
        entry, = catalog.loc[(catalog.row == row) & (catalog.seed == seed) &
                             (catalog.model == label)].itertuples()
        summary = ROOT / entry.source.replace("\\", "/")
        stem = summary.parents[1].name
        configs = REPORTS / "paper_noise/configs" if stem == "b1_chen_ggnn_f43_seed456" else CONFIGS
        fitted = load_trained_model(summary.parents[2], stem, seed, configs)
        model = fitted.scorer.to(device).eval()
        if model.feature_set != "relative43" or sum(p.numel() for p in model.parameters()) != entry.n_params:
            raise ValueError(f"Incompatible checkpoint for {name} at row {row}, seed {seed}")
        models[name] = model
        weights = summary.parent / "artifacts" / f"{fitted.spec.model_id}.pt"
        sources[name] = dict(summary=str(summary.relative_to(ROOT)), weights_sha256=sha256(weights.read_bytes()).hexdigest())
    return models, sources


def captured_baseline(name, model, sample, edges):
    # GATv2 adds exactly these loops at every layer. Their indices are fixed at batch size 1.
    if name == "GATv2 f43":
        model = deepcopy(model)
        for layer in model.convs:
            if not layer.add_self_loops:
                raise ValueError("Expected GATv2 f43 with its standard self loops")
            layer.add_self_loops = False
        edges, _ = remove_self_loops(edges)
        edges, _ = add_self_loops(edges, num_nodes=sample.shape[0])

    static_input = sample.to(edges.device).clone()
    current = torch.cuda.current_stream(edges.device)
    warmup = torch.cuda.Stream(device=edges.device)
    warmup.wait_stream(current)
    with torch.cuda.stream(warmup):
        for _ in range(3):
            model.encode(static_input, edges)
    current.wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=warmup):
        scores = model.encode(static_input, edges)

    def encode(snapshot):
        static_input.copy_(snapshot)
        graph.replay()
        return scores.clone()

    # CUDA Graph replays use the original parameter and adjacency storage.
    encode.capture_inputs = (model, edges)
    return encode


def hop_distances(edges, targets, n_nodes):
    src, dst = edges.numpy()
    graph = csr_matrix((np.ones(len(src)), (src, dst)), shape=(n_nodes, n_nodes))
    sources, inverse = np.unique(targets, return_inverse=True)
    distances = shortest_path(graph, directed=False, unweighted=True, indices=sources)
    return distances, inverse


def build_encoders(catalog, row, seed, device, edges, sample, include_graphs):
    peer = FusionSource(row, seed)
    peer.load(device)
    models, sources = load_baselines(catalog, row, seed, device)
    models[PEER] = peer.model
    sources[PEER] = [dict(summary=str(summary.relative_to(ROOT)), weights_sha256=digest)
                     for (summary, _), digest in zip(peer.specs, peer.weight_digests, strict=True)]
    edges = edges.to(device)

    def eager_encoder(model):
        return lambda snapshot: model.encode(snapshot.to(device), edges)

    encoders = {(name, "eager"): eager_encoder(model) for name, model in models.items()}
    setup = {}
    if device.type == "cuda" and include_graphs:
        for name, model in models.items():
            torch.cuda.synchronize(device)
            reserved = torch.cuda.memory_reserved(device)
            start = perf_counter_ns()
            if name == PEER:
                runner = model.prepare_inference(edges, sample[:, 8], cuda_graph=True)
                encoders[name, "cuda_graph"] = runner.encode
            else:
                encoders[name, "cuda_graph"] = captured_baseline(name, model, sample, edges)
            torch.cuda.synchronize(device)
            setup[name] = dict(ms=(perf_counter_ns() - start) / 1e6,
                               cuda_reserved_bytes=torch.cuda.memory_reserved(device) - reserved)
    return encoders, sources, setup


def summarize(frame):
    # Accuracy counts each (seed, snapshot) once. Latency uses every timed repeat.
    accuracy = frame[frame.repeat == 0].groupby(GROUPS).agg(
        n_scored=("correct", "size"), top1=("correct", "mean"), bbe_hops=("bbe_hops", "mean"),
    )
    latency = frame.groupby(GROUPS).ms.agg(
        n_timed="size", p50_ms="median", p95_ms=lambda x: x.quantile(.95), p99_ms=lambda x: x.quantile(.99),
    )
    summary = accuracy.join(latency)
    summary["top1_pct"] = 100 * summary.pop("top1")
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", nargs="+", type=int, choices=[3, 9], default=[3, 9])
    parser.add_argument("--seeds", nargs="+", type=int, choices=[42, 123, 456], default=[42, 123, 456])
    parser.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    parser.add_argument("--conditions", nargs="+", choices=["clean", "40 dB", "30 dB", "20 dB"])
    parser.add_argument("--snapshots", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--eager-only", action="store_true")
    args = parser.parse_args()
    if min(args.snapshots, args.repeats, args.warmup) < 1 or args.out.exists():
        parser.error("Provide positive counts and an output directory that does not exist")

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    catalog = pd.read_csv(REPORTS / "current_comparison/all_by_seed.csv")
    rows, setups, cohorts = [], [], {}
    for row in args.rows:
        cohort, ids, targets, edges, snapshots = cohort_snapshots(row, args.snapshots)
        sample = snapshots["clean"][0]
        distances, distance_rows = hop_distances(edges, targets, len(sample))
        cohorts[row] = dict(feeder=cohort["feeder"], fault=cohort["fault"], snapshot_ids=ids.tolist(),
                            noise_seed=cohort["noise_seeds"][0])
        for device_name in args.devices:
            device = torch.device(device_name)
            threads = 16 if row == 9 and device_name == "cpu" else 2
            torch.set_num_threads(threads)
            for seed in args.seeds:
                encoders, sources, setup = build_encoders(catalog, row, seed, device, edges, sample,
                                                           not args.eager_only)
                setups.append(dict(row=row, seed=seed, device=device_name, checkpoint_summaries=sources,
                                   cuda_graph_setup=setup))
                for condition, inputs in snapshots.items():
                    if args.conditions and condition not in args.conditions:
                        continue
                    for index in np.resize(np.arange(len(ids)), args.warmup):
                        for encode in encoders.values():
                            evaluate(encode, inputs[index])
                    rng = np.random.default_rng([row, seed, 9671])
                    for repeat in range(args.repeats):
                        for index in rng.permutation(len(ids)):
                            results = {}
                            for position in rng.permutation(len(encoders)):
                                key = list(encoders)[position]
                                results[key] = evaluate(encoders[key], inputs[index])
                            for (name, mode), (logits, top1, ms) in results.items():
                                hop = distances[distance_rows[index], top1]
                                if not np.isfinite(hop) or not torch.isfinite(logits).all().item():
                                    raise ValueError(f"Invalid prediction for {name} at snapshot {ids[index]}")
                                top1_match = logits_match = None
                                if mode == "cuda_graph":
                                    reference, reference_top1, _ = results[name, "eager"]
                                    top1_match = top1 == reference_top1
                                    logits_match = torch.allclose(logits, reference, rtol=1e-4, atol=1e-5)
                                rows.append(dict(
                                    row=row, feeder=cohort["feeder"], nodes=len(sample), row_fault=cohort["fault"],
                                    device=device_name, threads=threads, mode=mode, model=name, seed=seed,
                                    condition=condition, repeat=repeat, snapshot=int(ids[index]),
                                    target=int(targets[index]), top1=top1, correct=top1 == targets[index],
                                    bbe_hops=int(hop), ms=ms, graph_top1_match=top1_match,
                                    graph_logits_match=logits_match,
                                ))
                print(f"row {row} | {cohort['feeder']} | {device_name} | seed {seed} complete", flush=True)
                del encode, encoders, results
    frame = pd.DataFrame(rows)
    unstable = int((frame.groupby([*GROUPS, "seed", "snapshot"]).top1.nunique() != 1).sum())
    args.out.mkdir(parents=True)
    frame.to_csv(args.out / "samples.csv.gz", index=False)
    summarize(frame).to_csv(args.out / "summary.csv")
    metadata = dict(
        settings={k: v for k, v in vars(args).items() if k != "out"}, cpu=cpu_name(),
        gpu=torch.cuda.get_device_name() if "cuda" in args.devices else None, torch=torch.__version__,
        cuda=torch.version.cuda, cohorts=cohorts, setups=setups, unstable_top1_cases=unstable,
    )
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
