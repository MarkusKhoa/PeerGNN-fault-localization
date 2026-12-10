"""Select the source-only fusion control and assemble the PeerGNN ablation results."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from run_paper_noise import ROOT, SPLITS, load_test_dataset, noise_rms
from models.proposed.peer_snapshot_denoise import _tail_median, denoise_snapshot, has_estimable_tail
from peer_ablation_eval import (
    CONDITIONS, Hub, NOISE_LEVELS, REPLAY_ARMS, SEEDS, atomic_csv, atomic_json,
    bootstrap_paired, evaluate, read_scores, score_summary,
)
from run_peer_ablation import Fit, cohort_path, replay_predictor, sha256, source_view
from run_peer_paper_wrapup import (
    ARCHIVE_ROWS, EDGE_ROWS, MECHANISM_ROWS, POOL_OF, backbone_arms,
    archived_fit, replay_score, selected_score_path,
)
from training.experiment import load_experiment


LOG = logging.getLogger("peer_paper_report")
ROLES = ("linear", "periodic_clean", "periodic_gaussian")
POOLS = tuple(sorted(set(POOL_OF.values())))
PAIR_KEYS = ["seed", "condition", "draw", "scenario", "target"]
SOURCE_CONDITIONS = (None, *NOISE_LEVELS)


class SourceProvenanceError(ValueError):
    """A source pool cannot be used to select the fixed weights."""


def match_source_identity(dataset, pool, seed, role, ref, spec, fit):
    expected = set(dataset.feeders())
    if ref["summary"] is None:
        saved = torch.load(ROOT / ref["weights"], weights_only=True, map_location="cpu")
        if ((pool, role) != (2, "periodic_clean") or saved["seed"] != seed
                or saved["fold"] != SPLITS[pool] or set(saved["train"]) != expected
                or {fault for _, fault in dataset.grouped_local_indices()} != {"SLG"}):
            raise SourceProvenanceError("Shared clean checkpoint has a different training pool")
    else:
        saved = json.loads((ROOT / ref["summary"]).read_text(encoding="utf-8"))
        if (saved["seed"] != seed or saved["split"] != SPLITS[pool]
                or set(saved["train_feeders"]) != expected or saved["n_train"] != len(fit)
                or saved["val_fraction"] != spec.val_fraction or saved["val_split"] != spec.val_split
                or saved["val_feeders"] != list(spec.val_feeders) or not saved["val_metrics"]):
            raise SourceProvenanceError(f"Checkpoint summary disagrees with the reconstructed split: {ref['summary']}")


def source_holdout(dataset, pool, seed, refs):
    validation = {}
    fittings = {}
    roster = {}
    for role in ROLES:
        ref = refs[role]
        spec = load_experiment(ROOT / ref["config"])
        if spec.retrain_full or spec.val_fraction <= 0 or spec.negative_ratio is not None:
            raise SourceProvenanceError(f"No reproducible source validation split for {role}")
        fit, val = source_view(dataset, spec, seed)
        match_source_identity(dataset, pool, seed, role, ref, spec, fit)
        fittings[role] = fit.grouped_local_indices()
        validation[role] = val.grouped_local_indices()
        roster[role] = {"fit": len(fit), "validation": len(val), "weight_sha256": ref["sha256"]}
    common = {}
    for key in sorted(set.intersection(*(set(valid) for valid in validation.values()))):
        ids = set.intersection(*(set(valid[key]) for valid in validation.values()))
        if any(ids.intersection(fit.get(key, ())) for fit in fittings.values()):
            raise SourceProvenanceError("Calibration scenario appears in fitting")
        if ids:
            common[key] = np.array(sorted(ids), dtype=np.int64)
    if not common:
        raise SourceProvenanceError("No common held-out source scenarios")
    roster["intersection"] = {f"{feeder}/{fault}": ids.tolist() for (feeder, fault), ids in common.items()}
    return common, roster


def fixed_grid():
    grid = [(a / 20, b / 20, (20 - a - b) / 20) for a in range(21) for b in range(21 - a)]
    return np.array([*grid, (1 / 3,) * 3], dtype=np.float64)


@torch.inference_mode()
def restored_expert_logits(model, host, x, edges):
    raw = host.numpy()
    noisy = has_estimable_tail(raw)
    if noisy.any():
        restored = raw.copy()
        for i in np.flatnonzero(noisy):
            medians = tuple(_tail_median(channel) for channel in raw[i, :, :8].T)
            restored[i] = denoise_snapshot(raw[i], tail_medians=medians)
        x = torch.from_numpy(restored).to(x)
    return torch.stack(model._expert_scores(x, edges, noisy, raw)), noisy


@torch.inference_mode()
def validate_grid(dataset, common, model, grid, device, draw):
    weights = torch.as_tensor(grid, dtype=torch.float32, device=device)
    correct = torch.zeros((len(SOURCE_CONDITIONS), len(grid)), dtype=torch.int64, device=device)
    nll = torch.zeros_like(correct, dtype=torch.float64)
    count = 0
    for (feeder, fault), indices in common.items():
        cache = dataset.feeder_cache(feeder, fault)
        hub = SimpleNamespace(cache=cache, device=device, edges=cache.edge_index.to(device),
                              rms=noise_rms(cache, indices, device))
        width = min(128, max(1, 100_000 // cache.batch.n_nodes))
        for offset in range(0, len(indices), width):
            ids = indices[offset:offset + width]
            target = torch.as_tensor(cache.batch.targets[ids], dtype=torch.long, device=device)
            for i, db in enumerate(SOURCE_CONDITIONS):
                host, x, edges = Hub.input_batch(hub, ids, db, draw)
                logits, _ = restored_expert_logits(model, host, x, edges)
                for start in range(0, len(grid), 32):
                    cell = slice(start, start + 32)
                    scores = torch.einsum("wk,kbn->wbn", weights[cell], logits)
                    correct[i, cell] += scores.argmax(dim=-1).eq(target).sum(dim=-1)
                    observed = scores.gather(2, target[None, :, None].expand(scores.shape[0], -1, 1)).squeeze(-1)
                    nll[i, cell] += (scores.logsumexp(dim=-1) - observed).sum(dim=-1, dtype=torch.float64)
            count += len(ids)
    return correct.cpu().numpy(), nll.cpu().numpy(), count


def select_fixed_weights(out, manifest, device):
    manifest_digest = sha256(out / "manifest.json")
    path = out / "fixed_weight_selection.json"
    if path.exists():
        selection = json.loads(path.read_text(encoding="utf-8"))
        if (selection["manifest_sha256"] != manifest_digest
                or selection["roster_sha256"] != sha256(out / "fixed_weight_source_roster.json")
                or selection["selection_code_sha256"] != sha256(Path(__file__))):
            raise ValueError("The frozen fixed-weight selection is incompatible with these inputs")
        return selection

    grid = fixed_grid()
    counts, losses = [], []
    roster = {"included": {}, "excluded": {}}
    draw = manifest["fixed_fusion"]["source_draw"]
    for pool in POOLS:
        dataset, _ = load_test_dataset(ROOT, SPLITS[pool], role="train")
        try:
            by_seed = {seed: source_holdout(dataset, pool, seed, manifest["references"][f"{pool}/{seed}"])
                       for seed in SEEDS}
        except SourceProvenanceError as error:
            roster["excluded"][pool] = str(error)
            LOG.warning("Excluded source pool %s from fixed weights: %s", pool, error)
            continue
        roster["included"][pool] = {}
        for seed, (common, provenance) in by_seed.items():
            source, _ = replay_predictor(pool, seed, device)
            correct, nll, n = validate_grid(dataset, common, source.model, grid, device, draw)
            counts.append(correct / n)
            losses.append(nll / n)
            roster["included"][pool][seed] = provenance
            LOG.info("Fixed weight source pool %s seed %s: %s held-out cases per condition", pool, seed, n)
            del source
        del dataset
    if not counts:
        raise ValueError("No source pool has a verified validation split for fixed fusion")
    accuracy = np.mean(counts, axis=(0, 1))
    nll = np.mean(losses, axis=(0, 1))
    if not np.isfinite(nll).all():
        raise ValueError("A fixed fusion candidate produced a nonfinite source validation loss")
    uniform_dist = ((grid - 1 / 3) ** 2).sum(axis=1)
    winner = min(range(len(grid)), key=lambda i: (-round(float(accuracy[i]), 14), nll[i],
                                                 uniform_dist[i], tuple(grid[i])))
    roster_path = out / "fixed_weight_source_roster.json"
    atomic_json(roster_path, roster)
    atomic_csv(out / "fixed_weight_grid.csv", pd.DataFrame({
        **dict(zip(ROLES, grid.T, strict=True)), "validation_top1": accuracy, "validation_nll": nll,
        "selected": np.arange(len(grid)) == winner,
    }))
    selection = {
        "manifest_sha256": manifest_digest, "roster_sha256": sha256(roster_path),
        "selection_code_sha256": sha256(Path(__file__)),
        "weights": dict(zip(ROLES, grid[winner].tolist(), strict=True)),
        "validation_top1": float(accuracy[winner]), "validation_nll": float(nll[winner]),
        "pools": list(roster["included"]), "excluded": roster["excluded"], "candidate_count": len(grid),
    }
    atomic_json(path, selection)
    LOG.info("Frozen source-selected fixed weights %s", selection["weights"])
    return selection


def fixed_score_path(out, row, seed):
    return out / "scores/fixed" / str(row) / f"{seed}.csv.gz"


def fixed_fusion(out, manifest, device):
    selection = select_fixed_weights(out, manifest, device)
    weights = torch.tensor([selection["weights"][role] for role in ROLES], device=device)
    for row in SPLITS:
        cohort = json.loads(cohort_path(row).read_text(encoding="utf-8"))
        hub = None
        for seed in SEEDS:
            path = fixed_score_path(out, row, seed)
            if path.exists():
                read_scores(path, ("fixed",), cohort)
                continue
            if hub is None:
                hub = Hub(row, cohort_path(row), device)
            source, _ = replay_predictor(row, seed, device)

            def predict(host, x, edges):
                logits, noisy = restored_expert_logits(source.model, host, x, edges)
                return {"fixed": (torch.einsum("k,kbn->bn", weights, logits), noisy)}

            evaluate(hub, path, predict)
            del source
        del hub


@dataclass(frozen=True)
class Contrast:
    study: str
    label: str
    terms: tuple[tuple[str, int], ...]
    rows: tuple[int, ...]
    metric: str = "top1"
    clean_matched: bool = False

    @property
    def conditions(self):
        return tuple(map(str, NOISE_LEVELS)) if self.clean_matched else CONDITIONS

    @property
    def pillar(self):
        study = int(self.study[1:])
        if study <= 3:
            return "representation"
        return "relational" if study <= 6 else "inference"


def comparison(study, title, lhs, rhs, rows, **kwargs):
    return Contrast(study, title, ((lhs, 1), (rhs, -1)), rows, **kwargs)


BACKBONE_CONTRASTS = (
    comparison("A1", "Base 19 − raw 9", "backbone_base", "backbone_raw", MECHANISM_ROWS),
    comparison("A1", "Full 43 − base 19", "f43_full", "backbone_base", MECHANISM_ROWS),
    comparison("A1", "Full 43 − raw 9", "f43_full", "backbone_raw", MECHANISM_ROWS),
    comparison("A2", "Full − no Midrank", "f43_full", "no_midrank", MECHANISM_ROWS),
    comparison("A2", "Full − no Max-scaled", "f43_full", "no_max_scaled", MECHANISM_ROWS),
    comparison("A2", "Full − no Type-z", "f43_full", "no_type_z", MECHANISM_ROWS),
    comparison("A2", "Within-type z − global z", "f43_full", "global_z", MECHANISM_ROWS),
    comparison("A3", "Periodic − Linear", "periodic_matched", "f43_full", MECHANISM_ROWS),
    comparison("A3", "Periodic − Linear, noise-induced change", "periodic_matched", "f43_full",
               MECHANISM_ROWS, clean_matched=True),
    comparison("A4", "Full − no FiLM", "f43_full", "f43_no_film", ARCHIVE_ROWS),
    comparison("A5", "Both − neither", "f43_full", "edge_none", EDGE_ROWS),
    comparison("A5", "Both − score only", "f43_full", "edge_score_only", EDGE_ROWS),
    comparison("A5", "Both − message only", "f43_full", "edge_message_only", EDGE_ROWS),
    Contrast("A5", "Score × message interaction",
             (("f43_full", 1), ("edge_score_only", -1), ("edge_message_only", -1), ("edge_none", 1)), EDGE_ROWS),
    comparison("A6", "Full − no feeder context", "f43_full", "f43_edge", ARCHIVE_ROWS),
    comparison("A6", "Full − no context, top-ranked error at 1–2 hops", "f43_full", "f43_edge",
               ARCHIVE_ROWS, metric="wrong_1_2_hops"),
)
FUSION_CONTRASTS = (
    *(comparison("A7", f"Adaptive − {role.replace('_', ' ')}", "weighted", role, tuple(SPLITS)) for role in ROLES),
    comparison("A7", "Adaptive − equal", "weighted", "mean", tuple(SPLITS)),
    comparison("A7", "Adaptive − source-fixed", "weighted", "fixed", tuple(SPLITS)),
    comparison("A8", "Adaptive with restoration − raw", "weighted", "weighted_no_denoise", tuple(SPLITS)),
    comparison("A8", "Equal with restoration − raw", "mean", "mean_no_denoise", tuple(SPLITS)),
    comparison("A8", "Adaptive − equal on raw snapshots", "weighted_no_denoise", "mean_no_denoise", tuple(SPLITS)),
    Contrast("A8", "Restoration × adaptive weighting interaction",
             (("weighted", 1), ("weighted_no_denoise", -1), ("mean", -1), ("mean_no_denoise", 1)), tuple(SPLITS)),
)
ALL_CONTRASTS = BACKBONE_CONTRASTS + FUSION_CONTRASTS
FAMILY_SIZES = {name: sum(len(c.rows) * len(c.conditions)
                          * (2 if c.metric == "top1" and not c.clean_matched else 1)
                          for c in ALL_CONTRASTS if c.pillar == name)
                for name in ("representation", "relational", "inference")}


def summarize_cells(frame, scope, row, summaries):
    for (arm, condition, seed, draw), cell in frame.groupby(["arm", "condition", "seed", "draw"], sort=False):
        summaries.append({"scope": scope, "row": row, "arm": arm, "condition": condition, "seed": seed,
                          "draw": draw, **score_summary(cell),
                          "wrong_1_2_hops": ((cell["rank"] > 1) & cell.bbe_hops.between(1, 2)).mean()})


def arm_metric_summary(scores):
    keys = ["scope", "row", "arm", "condition"]
    metrics = ["top1", "top3", "top5", "f1_weighted", "bbe_norm", "wbe_norm", "wrong_1_2_hops"]
    per_seed = scores.groupby([*keys, "seed"], sort=False)[metrics].mean()
    summary = per_seed.groupby(level=keys, sort=False).agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def per_arm_values(frame, arm, metric):
    cell = frame.loc[frame.arm == arm].set_index(PAIR_KEYS).sort_index()
    if metric == "top1":
        return cell["rank"].eq(1).astype(float)
    if metric == "bbe_norm":
        return cell.bbe_hops / cell.diameter
    if metric == "wrong_1_2_hops":
        return ((cell["rank"] > 1) & cell.bbe_hops.between(1, 2)).astype(float)
    raise ValueError(f"Unknown effect metric {metric}")


def paired_delta(frame, contrast, metric, cache):
    delta = None
    for arm, factor in contrast.terms:
        key = (arm, metric)
        if key not in cache:
            cache[key] = per_arm_values(frame, arm, metric)
        values = cache[key]
        if delta is not None and not delta.index.equals(values.index):
            raise ValueError(f"Unpaired scenarios or labels for {contrast.label}")
        delta = factor * values if delta is None else delta + factor * values
    cells = delta.rename("delta").reset_index()
    if not contrast.clean_matched:
        return cells
    join = ["seed", "scenario", "target"]
    clean = cells.loc[cells.condition == "clean_cohort", join + ["delta"]].rename(columns={"delta": "clean_delta"})
    noisy = cells.loc[cells.condition.isin(contrast.conditions)]
    relative = noisy.merge(clean, on=join, how="left", validate="many_to_one")
    if relative.clean_delta.isna().any():
        raise ValueError("A noisy scenario is absent from its seed's matched clean cohort")
    return relative.assign(delta=relative.delta - relative.clean_delta)


def add_effects(frame, contrasts, row, effects, paired_cells):
    cache = {}
    arms = set(frame.arm)
    for contrast in contrasts:
        if row not in contrast.rows or any(arm not in arms for arm, _ in contrast.terms):
            continue
        metrics = (contrast.metric,)
        if contrast.metric == "top1" and not contrast.clean_matched:
            metrics += ("bbe_norm",)
        for metric in metrics:
            paired = paired_delta(frame, contrast, metric, cache)
            for condition, cell in paired.groupby("condition", sort=False):
                key = {"study": contrast.study, "contrast": contrast.label, "pillar": contrast.pillar,
                       "row": row, "condition": condition, "metric": metric}
                effects.append({**key, **bootstrap_paired(cell, FAMILY_SIZES[contrast.pillar])})
                for (seed, draw), block in cell.groupby(["seed", "draw"], sort=False):
                    paired_cells.append({**key, "seed": seed, "draw": draw, "n": len(block),
                                         "effect_pp": 100 * block.delta.mean()})


def score_shards(out, manifest, row, fusion, partial):
    cohort = json.loads(cohort_path(row).read_text(encoding="utf-8"))
    shards = []
    if fusion:
        arms = (*REPLAY_ARMS, "fixed")
    else:
        arms = backbone_arms(row)
    missed = []
    for arm in arms:
        if fusion and arm != "fixed":
            continue
        for seed in SEEDS:
            path = (fixed_score_path(out, row, seed) if fusion
                    else selected_score_path(out, manifest, row, arm, seed))
            if not path.exists():
                missed.append(path)
    if missed and not partial:
        raise FileNotFoundError(f"{len(missed)} score files missing for row {row}, starting with {missed[0]}")
    if fusion:
        for seed in SEEDS:
            shards.append(read_scores(replay_score(row, seed), REPLAY_ARMS, cohort).assign(seed=seed))
        arms = ("fixed",)
    for arm in arms:
        paths = [(fixed_score_path(out, row, seed) if fusion else selected_score_path(out, manifest, row, arm, seed))
                 for seed in SEEDS]
        if all(path.exists() for path in paths):
            for seed, path in zip(SEEDS, paths, strict=True):
                shards.append(read_scores(path, (arm,), cohort).assign(seed=seed))
    return pd.concat(shards, ignore_index=True), missed


def parameters(out, manifest):
    records = []
    for pool in sorted({POOL_OF[row] for row in MECHANISM_ROWS}):
        for arm in ("f43_full", "periodic_matched"):
            for seed in SEEDS:
                if arm == "f43_full" and manifest["archive_reuse"][str(pool)]:
                    path = archived_fit(pool, arm, seed)
                else:
                    path = Fit(pool, arm, "linear", seed).path(out)
                if path.with_suffix(".json").exists():
                    saved = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                    records.append({"pool": pool, "arm": arm, "seed": seed,
                                    "parameters": saved["parameters"], "fit_epochs": saved["epochs"]})
    return pd.DataFrame(records)


def embedding_noise_degradation(scores):
    cells = scores.loc[(scores.scope == "backbone") & scores.row.isin(MECHANISM_ROWS)
                       & scores.arm.isin(("f43_full", "periodic_matched"))]
    join = ["row", "arm", "seed"]
    clean = cells.loc[cells.condition == "clean_cohort", join + ["top1"]].rename(columns={"top1": "clean_top1"})
    noisy = cells.loc[cells.condition.isin(map(str, NOISE_LEVELS)), join + ["condition", "draw", "top1"]]
    paired = noisy.merge(clean, on=join, how="left", validate="many_to_one")
    if paired.clean_top1.isna().any():
        raise ValueError("A3 is missing the matched clean Top-1")
    paired["top1_loss_pp"] = 100 * (paired.clean_top1 - paired.top1)
    paired["relative_top1_loss_pct"] = paired.top1_loss_pp / paired.clean_top1.where(paired.clean_top1 > 0)
    return paired


def plot_fusion(out, effects):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    rows = tuple(SPLITS)
    columns = ("clean_cohort", *map(str, NOISE_LEVELS))
    metric = effects.loc[effects.metric == "top1"]
    a7 = "Adaptive − source-fixed"
    if not metric.contrast.eq(a7).any():
        a7 = "Adaptive − equal"
    labels = (a7, "Adaptive with restoration − raw")
    tables = [metric.loc[metric.contrast == label].pivot(index="row", columns="condition", values="effect_pp")
              .reindex(index=rows, columns=columns).to_numpy() for label in labels]
    limit = max(1, np.nanmax(np.abs(tables)))
    cmap = LinearSegmentedColormap.from_list("fusion_top1", ["#27638B", "#F7F7F7", "#A75218"])
    cmap.set_bad("#E5E5E5")
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    style = {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.1), sharey=True, layout="constrained")
        for ax, table, title in zip(axes, tables, (f"(a) {a7}", "(b) Restoration on − off"), strict=True):
            image = ax.pcolormesh(np.arange(len(columns) + 1) - 0.5, np.arange(len(rows) + 1) - 0.5,
                                  table, cmap=cmap, norm=norm, shading="flat")
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_xticks(range(len(columns)), ("Clean", *map(str, NOISE_LEVELS)))
            ax.set_xlabel("SNR (dB)")
            ax.set_yticks(range(len(rows)), ["4/5" if row == 4 else str(row) for row in rows])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for (i, j), value in np.ndenumerate(table):
                label = "—" if not np.isfinite(value) else ("0.0" if abs(value) < 0.05 else f"{value:+.1f}")
                color = "white" if abs(value) / limit >= 0.66 else "#172535"
                ax.text(j, i, label, ha="center", va="center", color=color)
        axes[0].set_ylabel("Benchmark row")
        fig.colorbar(image, ax=axes, shrink=0.87, pad=0.03, label="ΔTop-1 (percentage points)")
        fig.savefig(out / "fusion_ablation.pdf")
        fig.savefig(out / "fusion_ablation.png", dpi=600)
        plt.close(fig)


def paper_table(out, effects):
    clean = effects.loc[effects.condition == "clean_full"]
    cells = clean.set_index(["study", "contrast", "row", "metric"]).effect_pp
    lines = [
        "# PeerGNN backbone ablations",
        "",
        "Each cell shows paired ΔTop-1 in percentage points / ΔBBE as a percentage of feeder diameter.",
        "Positive ΔTop-1 and negative ΔBBE favor the first arm. Results use each full clean split.",
        "Confidence intervals, noisy cohorts and the extra A4/A6 rows are in `paired_effects.csv`.",
        "",
        "| Study | Contrast | Row 2 | Row 6 | Row 7 | Row 9 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for c in BACKBONE_CONTRASTS:
        if c.metric != "top1" or c.clean_matched:
            continue
        values = []
        for row in (2, 6, 7, 9):
            if row not in c.rows or (row == 7 and c.study != "A5"):
                values.append("—")
            else:
                key = (c.study, c.label, row)
                top1, bbe = (cells.get((*key, metric)) for metric in ("top1", "bbe_norm"))
                values.append(f"{top1:+.2f} / {bbe:+.2f}" if top1 is not None else "Pending")
        lines.append(f"| {c.study} | {c.label} | {' | '.join(values)} |")
    (out / "paper_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def results_text(effects):
    summaries = (
        ("A1", "Full 43 − raw 9", "clean_full", "Using all 43 node features changed clean Top-1"),
        ("A2", "Within-type z − global z", "clean_full", "Within-type z-scores changed clean Top-1"),
        ("A3", "Periodic − Linear, noise-induced change", "20", "The periodic-minus-linear gap shifted at 20 dB"),
        ("A4", "Full − no FiLM", "clean_full", "Adding FiLM changed clean Top-1"),
        ("A5", "Both − score only", "clean_full", "Adding edge-conditioned messages changed clean Top-1"),
        ("A6", "Full − no feeder context", "clean_full", "Feeder-wide context changed clean Top-1"),
        ("A7", "Adaptive − source-fixed", "20", "Adaptive weighting relative to source-fixed weights changed Top-1 at 20 dB"),
        ("A8", "Adaptive with restoration − raw", "20", "Restoration changed Top-1 at 20 dB"),
        ("A8", "Adaptive with restoration − raw", "40", "Restoration changed Top-1 at 40 dB"),
    )
    lines = []
    for study, label, condition, title in summaries:
        cell = effects.loc[(effects.study == study) & (effects.contrast == label)
                           & (effects.condition == condition) & (effects.metric == "top1"), "effect_pp"]
        if not cell.empty:
            lines.append(f"- **{study}.** {title} by {cell.min():+.2f} to {cell.max():+.2f} percentage points "
                         f"across {len(cell)} rows.")
    return lines


def summarize_paper(out, manifest, *, partial=False):
    summaries, effects, paired_cells, missing = [], [], [], []
    for fusion, contrasts, rows in ((False, BACKBONE_CONTRASTS, ARCHIVE_ROWS),
                                    (True, FUSION_CONTRASTS, tuple(SPLITS))):
        scope = "fusion" if fusion else "backbone"
        for row in rows:
            frame, missed = score_shards(out, manifest, row, fusion, partial)
            missing.extend(missed)
            summarize_cells(frame, scope, row, summaries)
            add_effects(frame, contrasts, row, effects, paired_cells)
            del frame
            LOG.info("Summarized %s row %s", scope, row)
    results = out / "interim" if partial else out
    results.mkdir(parents=True, exist_ok=True)
    summaries = pd.DataFrame(summaries)
    effects = pd.DataFrame(effects)
    atomic_csv(results / "scores_by_seed_draw.csv", summaries)
    atomic_csv(results / "arm_metrics.csv", arm_metric_summary(summaries))
    atomic_csv(results / "paired_effects.csv", effects)
    atomic_csv(results / "paired_effects_by_seed_draw.csv", pd.DataFrame(paired_cells))
    atomic_csv(results / "embedding_parameters.csv", parameters(out, manifest))
    atomic_csv(results / "embedding_noise_degradation.csv", embedding_noise_degradation(summaries))
    periodic = ROOT / "reports/peer_ablation/20261203-periodic-clean-components/clean_architecture_contrasts.csv"
    supplement = pd.read_csv(periodic)
    atomic_csv(results / "archived_periodic_clean_components.csv",
               supplement[supplement.component.isin(("device_type_film", "feeder_pooling"))])
    adverse = effects.loc[(effects.metric == "top1") & (effects.effect_pp < 0)].sort_values("effect_pp")
    atomic_csv(results / "negative_top1_contrasts.csv", adverse)
    paper_table(results, effects)
    plot_fusion(results, effects)
    selection = out / "fixed_weight_selection.json"
    info = json.loads(selection.read_text(encoding="utf-8")) if selection.exists() else {}
    if not partial and len(effects) != sum(FAMILY_SIZES.values()):
        raise ValueError("Final effect table does not cover the frozen contrast families")
    atomic_json(results / "report_status.json", {
        "complete": not missing, "missing_score_files": [str(path.relative_to(out)) for path in missing],
        "contrast_family_sizes": FAMILY_SIZES, "fixed_selection": info,
        "effect_scale": "100 × paired mean difference",
    })
    documentation = [
        "# PeerGNN paper ablation A1–A8",
        "",
        f"Status **{'interim' if missing else 'complete'}**. Pending score files {len(missing)}.",
        "",
        "A1–A6 use matched single backbones on raw snapshots. A4 and A6 reuse matched archived refits. "
        "The separately archived periodic-clean comparisons use their historical recipe.",
        "A7 and A8 reuse the deployed expert triplets with the same benchmark scenarios and noise draws.",
        f"The fixed-fusion source weights (Linear / Periodic clean / Periodic Gaussian) are "
        f"{info.get('weights', 'pending source validation')}.",
        "",
        "The paired effects average the matched seed/draw differences per scenario. "
        "Intervals use 20,000 resamples of fault locations within each benchmark row. "
        f"Adjusted 95% intervals use Bonferroni correction across the frozen effect families {FAMILY_SIZES}. "
        "These intervals condition on the evaluated feeders and seeds.",
        "Arm means and standard deviations use one value per checkpoint seed after averaging its noise draws.",
        "A3 noise-induced change subtracts the periodic-minus-linear difference on the same clean scenarios. "
        "A6 reports the fraction of all cases where the top-ranked node is wrong by one or two hops.",
        "",
        "## Figure caption",
        "",
        "**Noise-adaptive inference.** (a) Adaptive logit fusion compared with "
        f"{'source-selected fixed weighting' if effects.contrast.eq('Adaptive − source-fixed').any() else 'equal weighting'}. "
        "(b) Snapshot restoration enabled compared with bypassed restoration, using identical experts, "
        "routing and adaptive weights. Each cell reports the paired Top-1 difference in percentage points. "
        "Each row uses the same 1,024 scenarios in the clean and noisy columns. "
        "Noisy cells average three checkpoint seeds and three Gaussian noise draws.",
        "",
        "The benchmark uses as-released scaling and previously inspected development rows. "
        "Conclusions apply to these benchmark conditions.",
        "",
        "## Observed effects across evaluated rows",
        "",
        *results_text(effects),
    ]
    (results / "report.md").write_text("\n".join(documentation) + "\n", encoding="utf-8")
