"""Remove one module at a time from the frozen PeerGNN fusion on clean snapshots."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import partial
import gzip
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_paper_noise import METRICS, ROOT, SPLITS
from run_peer_ablation import cohort_path, reference_descriptor, sha256
from score_peer_expert_fusion import FusionSource
from peer_ablation_eval import Hub, SEEDS, atomic_csv, atomic_json, event_frame, score_summary
from models.proposed.contrast_gnn import N_BASE, N_CONTRAST, N_FEATURES, TYPE_CHANNEL
from models.proposed.peer_snapshot_denoise import has_estimable_tail


LOG = logging.getLogger("peer_module_drops")
ROW_ORDER = (2, 3, 9, 6, 7, 8, 4)
NODE_FEATURES = {
    "no_node_delta_ratio": slice(TYPE_CHANNEL, N_BASE),
    "no_node_rank": slice(N_BASE, N_BASE + N_CONTRAST),
    "no_node_max": slice(N_BASE + N_CONTRAST, N_BASE + 2 * N_CONTRAST),
    "no_node_type_z": slice(N_BASE + 2 * N_CONTRAST, N_FEATURES),
    "no_peer_node_stats": slice(N_BASE, N_FEATURES),
}
EDGE_FEATURES = {
    "no_electrical_edge": slice(0, 2 * N_CONTRAST),
    "no_bfs_direction": slice(-1, None),
}
HIDDEN_MODULES = ("no_type_embedding", "no_film", "no_node_residual", "no_message_passing",
                  "no_feeder_pooling", "no_graph_ffn")
EXPERT_ARMS = FusionSource.roles
EXPERT_DROPS = ("no_linear", "no_periodic_clean", "no_periodic_gaussian")
ARMS = ("full", *NODE_FEATURES, *EDGE_FEATURES, *HIDDEN_MODULES, "no_sobol", *EXPERT_DROPS)
PRIMARY_ARMS = ("full", "no_peer_node_stats", "no_node_residual", "no_message_passing", "no_feeder_pooling")
FUSION_ARMS = ("full", *EXPERT_ARMS, *EXPERT_DROPS)


def masked_inputs(_module, args, *, keep):
    return (args[0].masked_fill(~keep, 0),)


def zero_output(_module, _args, output):
    return torch.zeros_like(output)


def skip_residual(_module, args, _output):
    return args[0]


def hook_modules(expert, arm):
    if arm == "no_type_embedding":
        return (expert.type_emb,)
    if arm == "no_film":
        return tuple(block.film for block in expert.blocks)
    if arm == "no_node_residual":
        return tuple(expert.blocks)
    if arm == "no_message_passing":
        return tuple(layer.attn_out for layer in expert.layers)
    if arm == "no_feeder_pooling":
        return tuple(layer.ctx for layer in expert.layers if layer.virtual_node)
    if arm == "no_graph_ffn":
        return tuple(layer.ffn for layer in expert.layers)
    raise ValueError(f"Unknown hidden module {arm}")


def install(stack, experts, arm):
    for expert in experts:
        if arm in NODE_FEATURES or arm in EDGE_FEATURES:
            node = arm in NODE_FEATURES
            module = expert.in_proj if node else expert.edge_mlp
            if module is None:
                continue
            if expert.n_input_features != N_FEATURES or expert.signed_current_rank:
                raise ValueError("Expected the f43 backbone and 17-component edge inputs")
            length = N_FEATURES if node else 2 * N_CONTRAST + 1
            keep = torch.ones(length, device=next(expert.parameters()).device, dtype=torch.bool)
            keep[(NODE_FEATURES if node else EDGE_FEATURES)[arm]] = False
            if node:
                keep = keep.repeat_interleave(expert.d_embed)
            stack.callback(module.register_forward_pre_hook(partial(masked_inputs, keep=keep)).remove)
        else:
            hook = skip_residual if arm == "no_node_residual" else zero_output
            for module in hook_modules(expert, arm):
                if module is not None:
                    stack.callback(module.register_forward_hook(hook).remove)


@torch.inference_mode()
def module_scores(model, host, x, edges, arms):
    raw = host.numpy()
    if has_estimable_tail(raw).any():
        raise ValueError("Expected clean snapshots that route to Sobol without denoising")
    if not model._can_share_node_inputs(raw) or model.agreement_gate or model.hop_penalty:
        raise ValueError("Expected the frozen three-expert fusion without optional gates")
    experts = (model.adjusted.backbone, model.periodic_clean, model.periodic_gaussian)
    prepared = experts[0]._prepare_node_inputs(x)
    z = model.adjusted._expected_type_z(x)
    zero_noise = x.new_zeros((len(x), 1))

    def encode():
        return tuple(expert._encode_prepared(x, edges, prepared, type_z=z if i == 0 else None)
                     for i, expert in enumerate(experts))

    baseline = encode()
    yield "full", model._combine_scores(*baseline, zero_noise, edges)
    for arm, logits in zip(EXPERT_ARMS, baseline, strict=True):
        if arm in arms:
            yield arm, logits
    if "no_sobol" in arms:
        without_sobol = (experts[0]._encode_prepared(x, edges, prepared), *baseline[1:])
        yield "no_sobol", model._combine_scores(*without_sobol, zero_noise, edges)
    for i, arm in enumerate(EXPERT_DROPS):
        if arm in arms:
            kept = [logits for j, logits in enumerate(baseline) if i != j]
            yield arm, (kept[0] + kept[1]) / 2
    for arm in (*NODE_FEATURES, *EDGE_FEATURES, *HIDDEN_MODULES):
        if arm in arms:
            with ExitStack() as hooks:
                install(hooks, experts, arm)
                logits = model._combine_scores(*encode(), zero_noise, edges)
            yield arm, logits


def verify_reference(model, hub, arms):
    host, x, edges = hub.input_batch(hub.full_ids[:4], None, 0)
    results = dict(module_scores(model, host, x, edges, arms))
    torch.testing.assert_close(results["full"], model.encode(x, edges), atol=1e-5, rtol=1e-4)
    if set(results) != set(arms) or not all(logits.isfinite().all() for logits in results.values()):
        raise ValueError("Incomplete or nonfinite module drops in smoke check")
    if arms == FUSION_ARMS:
        expert_logits = [results[arm] for arm in EXPERT_ARMS]
        torch.testing.assert_close(results["full"], torch.stack(expert_logits).mean(dim=0))
        for i, arm in enumerate(EXPERT_DROPS):
            other_experts = [logits for j, logits in enumerate(expert_logits) if j != i]
            torch.testing.assert_close(results[arm], torch.stack(other_experts).mean(dim=0))
    torch.testing.assert_close(results["full"], model.encode(x, edges), atol=1e-5, rtol=1e-4)


def evaluate_clean(model, hub, path, arms):
    width = min(128, max(1, 360_000 // hub.cache.batch.n_nodes))
    tmp = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
        offset = 0
        while offset < len(hub.full_ids):
            batch = hub.full_ids[offset:offset + width]
            host = x = frame = None
            try:
                host, x, edges = hub.input_batch(batch, None, 0)
                # Release logits after each arm instead of storing every full tensor on the GPU.
                frames = [event_frame(hub, batch, {arm: logits}, "clean_full", 0)
                          for arm, logits in module_scores(model, host, x, edges, arms)]
                frame = pd.concat(frames, ignore_index=True)
            except torch.cuda.OutOfMemoryError:
                if width == 1:
                    raise
                host = x = None
                width = max(1, width // 2)
                torch.cuda.empty_cache()
                continue
            frame.to_csv(stream, index=False, header=offset == 0)
            offset += len(batch)
    tmp.replace(path)
    LOG.info("Scored %s", path)


def summarize(out, arms):
    seed_scores = []
    for row in ROW_ORDER:
        cohort = json.loads(cohort_path(row).read_text(encoding="utf-8"))
        for seed in SEEDS:
            path = out / "events" / str(row) / f"{seed}.csv.gz"
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            if set(frame.arm) != set(arms) or frame.duplicated(["arm", "scenario"]).any():
                raise ValueError(f"Invalid arm and event roster in {path}")
            for arm, values in frame.groupby("arm"):
                if not np.array_equal(np.sort(values.scenario), np.arange(cohort["n_full"])):
                    raise ValueError(f"Incomplete event coverage for {arm} in {path}")
                seed_scores.append({"row": row, "seed": seed, "arm": arm, **score_summary(values)})
    if not seed_scores:
        return
    by_seed = pd.DataFrame(seed_scores).drop(columns="denoised_fraction")
    atomic_csv(out / "by_seed.csv", by_seed)
    complete = by_seed.groupby("row").seed.nunique()
    by_seed = by_seed[by_seed.row.isin(complete[complete == len(SEEDS)].index)]
    if by_seed.empty:
        return
    averaged = by_seed.groupby(["row", "arm"], as_index=False)[["n", *METRICS]].mean()
    full = averaged[averaged.arm == "full"].set_index("row")[list(METRICS)]
    for metric in METRICS:
        # Positive means removing the module degrades performance.
        sign = -1 if metric.endswith("_norm") else 100
        averaged[f"loss_{metric}"] = sign * (averaged.row.map(full[metric]) - averaged[metric])
    atomic_csv(out / "complete_rows.csv", averaged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", nargs="+", choices=tuple(SPLITS), type=int, default=ROW_ORDER)
    parser.add_argument("--device", default="cuda")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--smoke", action="store_true")
    execution.add_argument("--prepare-only", action="store_true", help="Freeze the study manifest without scoring")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--primary-only", action="store_true", help="Limit the study to the four major modules")
    mode.add_argument("--fusion-only", action="store_true", help="Compare clean fusion with every expert subset")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    arms = FUSION_ARMS if args.fusion_only else PRIMARY_ARMS if args.primary_only else ARMS
    if args.smoke:
        hub = Hub(2, cohort_path(2), device)
        source = FusionSource(2, 42, shared_source=True)
        source.load(device)
        verify_reference(source.model, hub, arms)
        LOG.info("Module-drop smoke passed")
        return
    manifest = args.out / "manifest.json"
    identity = {"condition": "clean_full", "method": "disable one module at inference without refitting",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "arms": arms,
                "reference": {f"{row}/{seed}": reference_descriptor(row, seed) for row in ROW_ORDER for seed in SEEDS}}
    if args.prepare_only:
        checkpoints = {member["weights"]: member["sha256"] for members in identity["reference"].values()
                       for member in members.values()}
        for name, expected in checkpoints.items():
            if sha256(ROOT / name) != expected:
                raise ValueError(f"Reference checkpoint changed: {name}")
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != json.loads(json.dumps(identity)):
            raise ValueError(f"Study settings differ from {manifest}")
    else:
        atomic_json(manifest, identity)
    if args.prepare_only:
        LOG.info("Saved %s. Ready to score %s rows and %s arms", manifest, len(args.rows), len(arms))
        return
    for row in args.rows:
        pending = [(seed, args.out / "events" / str(row) / f"{seed}.csv.gz") for seed in SEEDS]
        pending = [(seed, path) for seed, path in pending if not path.exists()]
        if not pending:
            continue
        hub = Hub(row, cohort_path(row), device)
        for seed, path in pending:
            source = FusionSource(row, seed, shared_source=True)
            source.load(device)
            verify_reference(source.model, hub, arms)
            evaluate_clean(source.model, hub, path, arms)
            del source
        del hub
        summarize(args.out, arms)
    summarize(args.out, arms)


if __name__ == "__main__":
    main()
