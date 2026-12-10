"""Paired snapshot evaluation and report generation for the PeerGNN study."""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_paper_noise import METRICS, SPLITS, load_test_dataset, noise_rms
from eval.inference_study import NOISE_LEVELS, NOISE_SEEDS, TRAIN_SEEDS as SEEDS
from data.measurement_noise import add_measurement_noise, gaussian_noise
from metrics.localization import best_guess_hops, softmax, weighted_f1
from models.proposed.peer_expert_fusion import relative_noise
from models.proposed.peer_snapshot_denoise import _tail_median, denoise_snapshot, has_estimable_tail


LOG = logging.getLogger("peer_ablation")
MECHANISM_ROWS = (2, 4, 6, 7, 9)
REFIT_ROWS = (2, 4, 6)
REPLAY_ARMS = ("linear", "periodic_clean", "periodic_gaussian", "mean", "weighted",
               "mean_no_denoise", "weighted_no_denoise", "linear_no_sobol")
CONDITIONS = ("clean_full", "clean_cohort", *(str(db) for db in NOISE_LEVELS))
PRIMARY = (
    ("mechanism", 2, "clean_full", "rank_z_node", "z_node", "Rank khi đã có Z"),
    ("mechanism", 2, "clean_full", "rank_z_node", "rank_node", "Z khi đã có rank"),
    ("mechanism", 6, "clean_full", "rank_z_node", "z_node", "Rank khi đã có Z"),
    ("mechanism", 6, "clean_full", "rank_z_node", "rank_node", "Z khi đã có rank"),
    ("mechanism", 6, "clean_full", "f43_edge", "f43_direction", "Thuộc tính cạnh điện"),
    ("mechanism", 7, "clean_full", "f43_edge", "f43_direction", "Thuộc tính cạnh điện"),
    ("replay", 9, "30", "weighted", "mean", "Trọng số theo nhiễu"),
    ("replay", 9, "20", "weighted", "mean", "Trọng số theo nhiễu"),
    ("refit", 2, "clean_full", "refit_full", "refit_no_rank_z", "Rank và Z tại nút của fusion"),
    ("refit", 2, "clean_full", "refit_full", "refit_no_electrical_edge", "Cạnh điện trong fusion"),
    ("refit", 6, "clean_full", "refit_full", "refit_no_rank_z", "Rank và Z tại nút của fusion"),
    ("refit", 6, "clean_full", "refit_full", "refit_no_electrical_edge", "Cạnh điện trong fusion"),
)
MECHANISM_PAIRS = (
    ("base_node", "raw_node"), ("rank_node", "base_node"), ("z_node", "base_node"),
    ("rank_z_node", "z_node"), ("rank_z_node", "rank_node"), ("f43_node", "rank_z_node"),
    ("raw_adjacency", "raw_node"), ("f43_adjacency", "f43_node"), ("f43_direction", "f43_adjacency"),
    ("f43_edge", "f43_direction"), ("f43_full", "f43_edge"), ("f43_full", "f43_no_film"),
)
REPLAY_PAIRS = (
    ("mean", "linear"), ("weighted", "mean"), ("weighted_no_denoise", "mean_no_denoise"),
    ("mean", "mean_no_denoise"), ("weighted", "weighted_no_denoise"), ("linear", "linear_no_sobol"),
)
REFIT_PAIRS = (("refit_full", "refit_no_rank_z"), ("refit_full", "refit_no_electrical_edge"))


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_csv(path, frame):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


class Hub:
    """One benchmark target, including the frozen subset and channel RMS."""

    def __init__(self, row, path, device):
        from run_paper_noise import ROOT

        dataset, _ = load_test_dataset(ROOT, SPLITS[row])
        fields = json.loads(path.read_text(encoding="utf-8"))
        self.feeder = fields["feeder"]
        self.fault = fields["fault"]
        self.cache = dataset.feeder_cache(self.feeder, self.fault)
        self.full_ids = np.arange(fields["n_full"], dtype=np.int64)
        self.noise_ids = np.asarray(fields["indices"], dtype=np.int64)
        if (fields["split"] != SPLITS[row] or len(dataset) != len(self.full_ids) or
            len(self.noise_ids) != 1024 or np.unique(self.noise_ids).size != len(self.noise_ids) or
            not np.isin(self.noise_ids, self.full_ids).all()):
            raise ValueError(f"Invalid frozen scenario roster for row {row}")
        self.rms = noise_rms(self.cache, self.noise_ids, device)
        self.device = device
        self.edges = self.cache.edge_index.to(device)
        self.row = row

    def input_batch(self, ids, db, draw):
        batch = self.cache.batch
        host = torch.as_tensor(batch.features[ids], dtype=torch.float32)
        x = host.to(self.device)
        if db is not None:
            shape = (1, *host.shape[1:2], 8)
            if len(ids) == 1 or np.all(np.diff(ids) == 1):
                standard = gaussian_noise((len(ids), *shape[1:]), seed=draw,
                                          feeder_index=int(batch.feeder_index[0]), start=int(ids[0]))
            else:
                standard = np.concatenate([gaussian_noise(shape, seed=draw,
                                          feeder_index=int(batch.feeder_index[0]), start=int(i)) for i in ids])
            # Use the archive's device arithmetic, including its fused multiply-add.
            x = add_measurement_noise(x, torch.from_numpy(standard).to(x), self.rms * 10 ** (-db / 20))
            host = x.cpu()
        return host, x, self.edges


def mean_logits(experts):
    linear, clean, gaussian = experts
    return (linear + clean + gaussian) / 3


@torch.inference_mode()
def fusion_scores(model, host, x, edges, *, replay=False, arm=None):
    raw = host.numpy()
    noisy = has_estimable_tail(raw)
    estimates = np.zeros(len(raw), dtype=np.float32)
    if noisy.any():
        restored = raw.copy()
        for i in np.flatnonzero(noisy):
            medians = tuple(_tail_median(channel) for channel in raw[i, :, :8].T)
            restored[i] = denoise_snapshot(raw[i], tail_medians=medians)
            estimates[i] = relative_noise(raw[i], tail_medians=medians)
        adjusted = torch.from_numpy(restored).to(x)
    else:
        adjusted = x
    noise = torch.from_numpy(estimates).to(x)[:, None]
    experts = model._expert_scores(adjusted, edges, noisy, raw)
    weighted = model._combine_scores(*experts, noise, edges)
    if not replay:
        return {arm: (weighted, noisy)}
    unfiltered = model._expert_scores(x, edges, noisy, raw) if noisy.any() else experts
    # Sobol changes only the Linear expert on snapshots routed to clean.
    linear_no_sobol = experts[0]
    if not noisy.all():
        clean_ids = torch.as_tensor(np.flatnonzero(~noisy), device=x.device)
        linear_no_sobol = linear_no_sobol.clone()
        linear_no_sobol[clean_ids] = model.adjusted.backbone.encode(adjusted[clean_ids], edges)
    skipped = np.zeros_like(noisy)
    return {
        "linear": (experts[0], noisy), "periodic_clean": (experts[1], noisy),
        "periodic_gaussian": (experts[2], noisy), "mean": (mean_logits(experts), noisy),
        "weighted": (weighted, noisy), "mean_no_denoise": (mean_logits(unfiltered), skipped),
        "weighted_no_denoise": (model._combine_scores(*unfiltered, noise, edges), skipped),
        "linear_no_sobol": (linear_no_sobol, noisy),
    }


def event_frame(hub, ids, results, condition, draw):
    labels = hub.cache.batch.targets[ids]
    graph = hub.cache.graph
    distances = graph.hops[labels]
    chunks = []
    for arm, output in results.items():
        logits, denoised = output if isinstance(output, tuple) else (output, False)
        arr = logits.detach().cpu().numpy()
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite logits for {arm}, row {hub.row}, {condition}, draw {draw}")
        probs = softmax(arr)
        ranked = np.argsort(-probs, axis=1)
        rank = (ranked == labels[:, None]).argmax(axis=1) + 1
        prediction = probs.argmax(axis=1)
        top_two = np.take_along_axis(arr, ranked[:, :2], axis=1)
        chunks.append(pd.DataFrame({"scenario": ids, "target": labels, "prediction": prediction,
                       "rank": rank, "bbe_hops": best_guess_hops(prediction, labels, graph.hops),
                       "wbe_hops": np.einsum("bn,bn->b", probs, distances),
                       "diameter": graph.diameter, "margin": top_two[:, 0] - top_two[:, 1],
                       "denoised": denoised, "arm": arm, "condition": condition, "draw": draw}))
    return pd.concat(chunks, ignore_index=True)


@torch.inference_mode()
def evaluate(hub, path, predictor):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    width = min(128, max(1, 360_000 // hub.cache.batch.n_nodes))
    conditions = [(None, 0, hub.full_ids), *((db, draw, hub.noise_ids) for db in NOISE_LEVELS for draw in NOISE_SEEDS)]
    with gzip.open(tmp, "wt", newline="", encoding="utf-8", compresslevel=1) as stream:
        header = True
        for db, draw, ids in conditions:
            condition = "clean_full" if db is None else str(db)
            offset = 0
            while offset < len(ids):
                batch = ids[offset:offset + width]
                host = x = result = None
                try:
                    host, x, edges = hub.input_batch(batch, db, draw)
                    result = predictor(host, x, edges)
                    frame = event_frame(hub, batch, result, condition, draw)
                except torch.cuda.OutOfMemoryError:
                    if width == 1:
                        raise
                    host = x = result = None
                    width = max(1, width // 2)
                    torch.cuda.empty_cache()
                    continue
                frame.to_csv(stream, index=False, header=header)
                header = False
                if db is None:
                    cohort = frame.loc[frame.scenario.isin(hub.noise_ids)].assign(condition="clean_cohort")
                    cohort.to_csv(stream, index=False, header=False)
                offset += len(batch)
    tmp.replace(path)
    LOG.info("Scored %s", path)


@torch.inference_mode()
def source_margin(model, dataset, device, batcher):
    margins = []
    for (feeder, fault), indices in dataset.grouped_local_indices().items():
        cache = dataset.feeder_cache(feeder, fault)
        width = batcher.batch_size(feeder, cache.batch.n_nodes, training=False)
        edges = cache.edge_index.to(device)
        for offset in range(0, len(indices), width):
            batch = indices[offset:offset + width]
            logits = model.encode(torch.as_tensor(cache.batch.features[batch], device=device, dtype=torch.float32), edges)
            top = logits.topk(2, dim=1).values
            margins.append((top[:, 0] - top[:, 1]).cpu().numpy())
    return float(np.quantile(np.concatenate(margins), .25))


def bootstrap_paired(frame, family_size):
    """Average paired seed/draw differences per event, then resample fault locations."""
    events = frame.groupby(["scenario", "target"], sort=False).delta.mean()
    clusters = events.groupby(level="target").agg(["sum", "count"])
    sums = clusters["sum"].to_numpy()
    counts = clusters["count"].to_numpy()
    rng = np.random.default_rng(20261202)
    values = []
    for _ in range(20):
        picks = rng.integers(len(clusters), size=(1000, len(clusters)))
        values.append(100 * sums[picks].sum(axis=1) / counts[picks].sum(axis=1))
    lower = 2.5 / family_size
    ci = np.percentile(np.concatenate(values), [2.5, 97.5, lower, 100 - lower])
    return {"effect_pp": float(100 * events.mean()), "n_locations": len(clusters), "n_events": len(events),
            "ci_low": ci[0], "ci_high": ci[1], "adjusted_low": ci[2], "adjusted_high": ci[3]}


def score_summary(frame):
    target = frame.target.to_numpy()
    prediction = frame.prediction.to_numpy()
    diam = frame.diameter.iloc[0]
    return {"n": len(frame), **{f"top{k}": (frame["rank"] <= k).mean() for k in (1, 3, 5)},
            "f1_weighted": weighted_f1(target, prediction), "bbe_norm": frame.bbe_hops.mean() / diam,
            "wbe_norm": frame.wbe_hops.mean() / diam, "denoised_fraction": frame.denoised.mean()}


def read_scores(path, arms, cohort):
    frame = pd.read_csv(path, dtype={"condition": str})
    expected = {(arm, condition, draw) for arm in arms for condition in CONDITIONS
                for draw in ((0,) if condition.startswith("clean") else NOISE_SEEDS)}
    keys = ["arm", "condition", "draw"]
    groups = frame.groupby(keys, sort=False)
    if set(groups.groups) != expected or frame.duplicated([*keys, "scenario"]).any():
        raise ValueError(f"Incomplete or duplicated scores in {path}")
    if frame[["rank", "margin", "wbe_hops"]].isna().any().any():
        raise ValueError(f"Missing predictions in {path}")
    for (_, condition, _), group in groups:
        ids = np.arange(cohort["n_full"]) if condition == "clean_full" else np.sort(cohort["indices"])
        if not np.array_equal(np.sort(group.scenario), ids):
            raise ValueError(f"Scenarios do not match the frozen cohort in {path}")
    labels = frame.groupby("scenario").target.nunique()
    if not labels.eq(1).all():
        raise ValueError(f"Conflicting labels in {path}")
    return frame


def pair_cases(frame, lhs, rhs):
    keys = ["seed", "condition", "draw", "scenario", "target"]
    left = frame.loc[frame.arm == lhs, keys + ["rank"]].set_index(keys)["rank"].sort_index()
    right = frame.loc[frame.arm == rhs, keys + ["rank", "margin"]].set_index(keys).sort_index()
    if not left.index.equals(right.index):
        raise ValueError(f"Unpaired events for {lhs} and {rhs}")
    right["delta"] = left.eq(1).astype(float) - right["rank"].eq(1).astype(float)
    return right[["delta", "margin"]].reset_index()


def add_comparisons(frame, family, row, pairs, primary, effects):
    for lhs, rhs in pairs:
        cases = pair_cases(frame, lhs, rhs)
        for (condition, seed, draw), cell in cases.groupby(["condition", "seed", "draw"], sort=False):
            effects.append({"family": family, "row": row, "lhs": lhs, "rhs": rhs, "condition": condition,
                            "seed": seed, "draw": draw, "n": len(cell), "delta_pp": 100 * cell.delta.mean()})
        for pid, (group, split, condition, a, b, title) in enumerate(PRIMARY, start=1):
            if (family, row, lhs, rhs) == (group, split, a, b):
                fit = bootstrap_paired(cases[cases.condition == condition], len(PRIMARY))
                primary.append({"id": pid, "family": family, "row": row, "condition": condition,
                                "lhs": lhs, "rhs": rhs, "effect": title, **fit})
        if family == "mechanism" and (lhs, rhs) == ("f43_edge", "f43_direction"):
            yield cases


def load_study_cell(out, family, row, arms, cohort, summary):
    shards = []
    for seed in SEEDS:
        files = [(f"{seed}.csv.gz", arms)] if family == "replay" else [(f"{arm}_{seed}.csv.gz", (arm,)) for arm in arms]
        for file, expected_arms in files:
            path = out / "scores" / family / str(row) / file
            frame = read_scores(path, expected_arms, cohort).assign(seed=seed)
            for (arm, condition, draw), part in frame.groupby(["arm", "condition", "draw"], sort=False):
                summary.append({"family": family, "row": row, "arm": arm, "condition": condition, "seed": seed,
                                "draw": draw, **score_summary(part)})
            shards.append(frame)
    return pd.concat(shards, ignore_index=True)


def subgroup_cases(out, row, cases):
    pool = 2 if row in REFIT_ROWS else row
    clean = cases[cases.condition == "clean_full"].copy()
    cutoffs = {}
    for seed in SEEDS:
        path = out / "fits" / f"row{pool}" / "f43_direction" / f"linear_{seed}.json"
        cutoffs[seed] = json.loads(path.read_text(encoding="utf-8"))["source_margin"]
    clean["low_margin"] = clean.margin <= clean.seed.map(cutoffs)
    for (seed, low), cell in clean.groupby(["seed", "low_margin"]):
        yield {"row": row, "seed": seed, "low_margin": low, "source_p25": cutoffs[seed],
               "n": len(cell), "delta_pp": 100 * cell.delta.mean()}


def archive_deltas(scores):
    from run_paper_noise import REPORTS

    fusion = scores[(scores.family == "replay") & (scores.arm == "weighted")]
    records = []
    for (row, seed), frame in fusion.groupby(["row", "seed"]):
        directory = "expert_fusion_shared_source" if row in REFIT_ROWS else "expert_fusion"
        archived = pd.read_csv(REPORTS / f"peer_noise_transfer/{directory}/row{row}_{seed}.csv",
                               dtype={"condition": str}).set_index("condition")
        for condition in ("clean_full", *(str(db) for db in NOISE_LEVELS)):
            item = frame[(frame.condition == condition) & (frame.draw == (0 if condition == "clean_full" else 2026))].iloc[0]
            for metric in METRICS:
                old = archived.at[condition, metric]
                records.append({"row": row, "seed": seed, "condition": condition, "metric": metric,
                                "replay": item[metric], "archive": old, "delta": item[metric] - old})
    return pd.DataFrame(records)


def summarize(out, mechanism, refit, jobs):
    from run_paper_noise import REPORTS

    if any(not job.path(out).is_file() for job in jobs):
        raise ValueError("The planned fits are incomplete")
    primary, scores, effects, subgroups = [], [], [], []
    roster = {"replay": (tuple(SPLITS), REPLAY_ARMS, REPLAY_PAIRS),
              "mechanism": (MECHANISM_ROWS, tuple(mechanism), MECHANISM_PAIRS),
              "refit": (REFIT_ROWS, tuple(refit), REFIT_PAIRS)}
    for family, (rows, arms, pairs) in roster.items():
        for row in rows:
            cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text(encoding="utf-8"))
            frame = load_study_cell(out, family, row, arms, cohort, scores)
            for cases in add_comparisons(frame, family, row, pairs, primary, effects):
                subgroups.extend(subgroup_cases(out, row, cases))
            del frame
    results = pd.DataFrame(primary).sort_values("id")
    if results.id.tolist() != list(range(1, len(PRIMARY) + 1)):
        raise ValueError("The planned primary contrasts are incomplete")
    atomic_csv(out / "primary.csv", results)
    score_table = pd.DataFrame(scores)
    atomic_csv(out / "scores_by_seed_draw.csv", score_table)
    atomic_csv(out / "paired_by_seed_draw.csv", pd.DataFrame(effects))
    atomic_csv(out / "edge_low_margin.csv", pd.DataFrame(subgroups))
    archive = archive_deltas(score_table)
    atomic_csv(out / "archive_replay.csv", archive)
    largest = archive.delta.abs().max()
    report = ["# Ablation PeerGNN", "", "Đối chứng chính là fusion theo nhiễu ba expert đã lưu checkpoint.",
              f"Đã đủ {len(jobs)} lượt fit. Sai khác tuyệt đối lớn nhất khi phát lại bảng gốc là {largest:.3g}.",
              "", "## So sánh Top‑1 đã khóa", "",
              "Hiệu ứng tính bằng điểm phần trăm. CI hiệu chỉnh dùng bootstrap vị trí lỗi và Bonferroni.", "",
              "| Row | Điều kiện | Đối chiếu | Δ Top‑1 | CI hiệu chỉnh | Vị trí |",
              "| --- | --- | --- | ---: | --- | ---: |"]
    for result in results.itertuples():
        report.append(f"| {result.row} | {result.condition} | {result.effect} | {result.effect_pp:+.2f} | "
                      f"[{result.adjusted_low:+.2f}, {result.adjusted_high:+.2f}] | {result.n_locations} |")
    report += ["", "Các kết quả mô tả benchmark phát triển `as_released`. Các khoảng tin cậy phản ánh lấy mẫu vị trí với seed và draw cố định.",
               "", "[Điểm từng seed và draw](scores_by_seed_draw.csv) · [Các đối chiếu ghép cặp](paired_by_seed_draw.csv) · "
               "[Nhóm ca margin thấp](edge_low_margin.csv) · [Đối chiếu lịch sử](archive_replay.csv)", ""]
    path = out / "report.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(report), encoding="utf-8")
    tmp.replace(path)
    LOG.info("Saved %s", path)
