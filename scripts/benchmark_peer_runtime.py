"""Compare prepared PeerGNN runners with the current encoder on identical snapshots."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from types import MethodType
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from benchmark_peer_latency import cohort_snapshots, cpu_name
from metrics.localization import softmax
from score_peer_expert_fusion import FusionSource


VARIANTS = {
    "prepared": {},
    "packed": {"packed": True},
    "graph_shared_noise": {"cuda_graph": True, "packed": False},
    "packed_graph_shared_noise": {"cuda_graph": True},
}


def evaluate(encode, snapshot):
    start = perf_counter_ns()
    logits = encode(snapshot)
    top1 = int(logits.argmax().item())
    return logits, top1, (perf_counter_ns() - start) / 1e6


def reference_methods(archive):
    if archive is None:
        return None
    with ZipFile(archive) as source:
        classes = {}
        for name in ("peer_snapshot_denoise", "contrast_gnn", "peer_expert_fusion"):
            path = f"models/proposed/{name}.py"
            namespace = {"__name__": f"peer_runtime_baseline_{name}"}
            exec(compile(source.read(path), path, "exec"), namespace)
            if name == "peer_expert_fusion":
                namespace["denoise_snapshot"] = classes["denoise_snapshot"]
            classes.update(namespace)
    return (classes["PeerExpertFusion"].encode, classes["ContrastGnn"]._hidden,
            classes["RelationalLayer"].forward)


def prepare(model, edges, node_types, device, names, baseline):
    encoders = {"reference": lambda sample: model.encode(sample.to(device), edges)}
    costs = {}
    for name in names:
        options = VARIANTS[name]
        if device.type != "cuda" and options.get("cuda_graph"):
            continue
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
        start = perf_counter_ns()
        runner = model.prepare_inference(edges, node_types, **options)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        costs[name] = {"setup_ms": (perf_counter_ns() - start) / 1e6}
        if device.type == "cuda":
            costs[name].update(
                cuda_allocated_bytes=torch.cuda.memory_allocated(device) - allocated,
                cuda_reserved_bytes=torch.cuda.memory_reserved(device) - reserved,
            )
        encoders[name] = runner.encode
    if baseline is not None:
        encode, hidden, relational = baseline
        model.encode = MethodType(encode, model)
        for expert in (model.adjusted.backbone, model.periodic_clean, model.periodic_gaussian):
            expert._hidden = MethodType(hidden, expert)
            for layer in expert.layers:
                layer.forward = MethodType(relational, layer)
    return encoders, costs


def verify(reference, candidate):
    before, top1_before, _ = reference
    after, top1_after, _ = candidate
    old = before.cpu().numpy()
    new = after.cpu().numpy()
    old_prob, new_prob = softmax(old), softmax(new)
    old_rank = np.argsort(-old_prob)[:5]
    new_rank = np.argsort(-new_prob)[:5]
    return dict(
        logits_match=bool(np.isfinite(old).all() and np.isfinite(new).all() and
                          np.allclose(new, old, rtol=1e-4, atol=1e-5)),
        max_abs_logit_diff=float(np.max(np.abs(new - old))),
        top1_match=top1_before == top1_after,
        top3_match=np.array_equal(old_rank[:3], new_rank[:3]),
        top5_match=np.array_equal(old_rank, new_rank),
        top1_margin=float(old_prob[old_rank[0]] - old_prob[old_rank[1]]),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", nargs="+", type=int, choices=[3, 9], default=[3, 9])
    parser.add_argument("--seeds", nargs="+", type=int, choices=[42, 123, 456], default=[42, 123, 456])
    parser.add_argument("--conditions", nargs="+", choices=["clean", "40 dB", "30 dB", "20 dB"])
    parser.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    parser.add_argument("--cpu-variants", nargs="*", choices=VARIANTS, default=["prepared"])
    parser.add_argument("--cuda-variants", nargs="*", choices=VARIANTS, default=["prepared"])
    parser.add_argument("--threads", nargs="+", type=int, default=[2])
    parser.add_argument("--snapshots", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--baseline-source", type=Path, help="Archive of the pre-change implementation.")
    args = parser.parse_args()
    if min(args.snapshots, args.repeats, args.warmup, *args.threads) < 1:
        parser.error("snapshot, repeat, warm-up and thread counts must be positive")
    if args.out.exists():
        parser.error("choose a new output directory")

    torch.set_num_interop_threads(1)
    torch.set_num_threads(args.threads[0])
    torch.set_float32_matmul_precision("highest")
    rows, setups = [], []
    baseline = reference_methods(args.baseline_source)
    for row in args.rows:
        cohort, ids, _, edges, inputs = cohort_snapshots(row, args.snapshots)
        for seed in args.seeds:
            for backend in args.devices:
                device = torch.device(backend)
                source = FusionSource(row, seed)
                source.load(device)
                model = source.model
                device_edges = edges.to(device)
                node_types = inputs["clean"][0, :, 8]
                names = args.cpu_variants if backend == "cpu" else args.cuda_variants
                encoders, costs = prepare(model, device_edges, node_types, device, names, baseline)
                setups.append(dict(row=row, seed=seed, device=backend, variants=costs))
                thread_reference = {} if backend == "cpu" and len(args.threads) > 1 else None
                for threads in args.threads if backend == "cpu" else [args.threads[0]]:
                    torch.set_num_threads(threads)
                    for condition, samples in inputs.items():
                        if args.conditions and condition not in args.conditions:
                            continue
                        for index in np.resize(np.arange(len(ids)), args.warmup):
                            for encode in encoders.values():
                                evaluate(encode, samples[index])
                        rng = np.random.default_rng([row, seed, 8072])
                        for repeat in range(args.repeats):
                            for index in rng.permutation(len(ids)):
                                results = {}
                                peak_bytes = {}
                                for name in rng.permutation(list(encoders)):
                                    if backend == "cuda":
                                        allocated = torch.cuda.memory_allocated(device)
                                        torch.cuda.reset_peak_memory_stats(device)
                                    results[name] = evaluate(encoders[name], samples[index])
                                    if backend == "cuda":
                                        peak_bytes[name] = torch.cuda.max_memory_allocated(device) - allocated
                                for name, result in results.items():
                                    checks = verify(results["reference"], result) if name != "reference" else {}
                                    if name == "reference" and thread_reference is not None:
                                        key = (condition, repeat, index)
                                        if threads == args.threads[0]:
                                            thread_reference[key] = result
                                        else:
                                            checks = verify(thread_reference[key], result)
                                    rows.append(dict(
                                        row=row, feeder=cohort["feeder"], seed=seed, device=backend, threads=threads,
                                        condition=condition, repeat=repeat, snapshot=int(ids[index]), variant=name,
                                        top1=result[1], ms=result[2], extra_cuda_peak_bytes=peak_bytes.get(name), **checks,
                                    ))
                    print(f"row {row} seed {seed} {backend} threads={threads} complete", flush=True)
                del encoders, model, source, device_edges
    frame = pd.DataFrame(rows)
    args.out.mkdir(parents=True)
    frame.to_csv(args.out / "samples.csv.gz", index=False)
    summary = frame.groupby(["row", "feeder", "device", "threads", "condition", "variant"]).ms.agg(
        n="size", p50_ms="median", p95_ms=lambda s: s.quantile(.95), p99_ms=lambda s: s.quantile(.99),
    )
    summary.to_csv(args.out / "summary.csv")
    (args.out / "metadata.json").write_text(json.dumps(
        dict(cpu=cpu_name(), torch=torch.__version__, cuda=torch.version.cuda, setups=setups), indent=2,
    ) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
