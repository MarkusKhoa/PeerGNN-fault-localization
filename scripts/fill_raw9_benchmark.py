"""Complete the raw9 benchmark without selecting checkpoints from test scores."""
import argparse
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

from run_paper_noise import CONFIGS, METRICS, REPORTS, ROOT, SPLITS, TRAIN_SEEDS, Source, load_test_dataset, noise_rms, score
from data.splits import split_spec_by_name
from models.baselines.factory import build_scorer
from training.dataset import split_train_val
from training.experiment import load_experiment
from training.run import run_one_experiment


MODELS = {
    "GAT raw9": "b3_chen_gat",
    "GraphSAGE raw9": "b4_chen_sage",
    "GGNN raw9": "b1_chen_ggnn",
}
CONDITIONS = ("clean_full", "40", "30", "20")
DEST = REPORTS / "raw9_completion"
HISTORICAL = REPORTS / "paper_noise/results"


def expected_archive_row(row, model):
    if row in (2, 3):
        return row
    if row in (4, 6):
        # Retain the original GGNN size-transfer checkpoint already used at both targets.
        return 4 if model == "GGNN raw9" else 2
    return None


def write_csv(frame, path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def checkpoint_digest(checkpoint):
    if checkpoint.suffix == ".json":
        saved = json.loads(checkpoint.read_text(encoding="utf8"))
        checkpoint = checkpoint.parent / "artifacts" / f"{saved['model_id']}.pt"
    return hashlib.sha256(checkpoint.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def training_data(row):
    return load_test_dataset(ROOT, SPLITS[row], role="train")


@lru_cache(maxsize=1)
def test_cohort(row):
    cohort = json.loads((HISTORICAL / f"cohort_row{row}.json").read_text())
    data, _ = load_test_dataset(ROOT, SPLITS[row])
    ids = np.asarray(cohort["indices"])
    eligible = data.grouped_local_indices()[(cohort["feeder"], cohort["fault"])]
    if (len(data) != cohort["n_full"] or len(ids) != 1024
            or len(np.unique(ids)) != len(ids) or not np.isin(ids, eligible).all()
            or cohort["noise_seeds"] != [2026] or cohort["snr_db"] != [40, 30, 20]):
        raise ValueError(f"Unexpected benchmark cohort at row {row}")
    return cohort, data.feeder_cache(cohort["feeder"], cohort["fault"]), eligible, ids


@lru_cache(maxsize=1)
def split_specs():
    protocol = yaml.safe_load((ROOT / "configs/protocol.yaml").read_text(encoding="utf8"))
    return {row: split_spec_by_name(protocol, split) for row, split in SPLITS.items()}


def confirm_source(source_row, target_row, feeders):
    specs = split_specs()
    source, target = specs[source_row], specs[target_row]
    if (set(feeders) != set(target.train_feeders) or set(feeders) & set(target.test_feeders)
            or source.fault_types != target.fault_types):
        raise ValueError(f"Wrong source pool for row {target_row}")


def new_checkpoint(row, model, seed):
    path = DEST / "checkpoints" / f"row{row}_{MODELS[model]}_{seed}.pt"
    stem = MODELS[model] + (f"_row{row}" if model == "GGNN raw9" else "")
    config_path = CONFIGS / f"{stem}.yaml"
    spec = replace(load_experiment(config_path), split=SPLITS[row])
    split = split_specs()[row]
    config_digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    identity = dict(row=row, model=model, seed=seed, source_feeders=list(split.train_feeders),
                    source_fault=list(split.fault_types), config=config_path.relative_to(ROOT).as_posix(),
                    config_sha256=config_digest)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"Checkpoint provenance changed at {path}")
    else:
        pool, config = training_data(row)
        confirm_source(row, row, pool.feeders())
        _, validation = split_train_val(pool, fraction=spec.val_fraction, seed=seed, mode=spec.val_split,
                                        val_feeders=spec.val_feeders, forbidden_feeders=split.test_feeders)
        # The existing harness uses source validation in both its selection and final metrics pass.
        result, scorer = run_one_experiment(config, spec, split, logging.getLogger("raw9"),
                                            seed=seed, train_data=pool, eval_data=validation)
        saved = dict(identity=identity, weights={k: v.cpu() for k, v in scorer.state_dict().items()},
                     selected=result.selected, val_metrics=result.val_metrics, grid_trials=list(result.grid_trials),
                     n_fit=result.n_train, n_val=len(validation), epochs_ran=result.epochs)
        staging = path.with_suffix(".tmp")
        torch.save(saved, staging)
        staging.replace(path)
        print(f"Locked row {row} {model} seed {seed}: {result.selected}", flush=True)
    scorer = build_scorer(spec, seed=seed, overrides=saved["selected"])
    scorer.load_state_dict(saved["weights"])
    return path, scorer.eval()


class Predictor:
    def __init__(self, path, scorer):
        self.summary = path
        self.scorer = scorer

    def load(self, device):
        scorer = self.scorer.to(device)
        return lambda x, edges: scorer.encode(x, edges).cpu().numpy()


def score_conditions(predictor, row, conditions, device):
    _, cache, full_ids, ids = test_cohort(row)
    records = []
    if "clean_full" in conditions:
        full = next(score(predictor, cache, full_ids, device, [], None))
        records.append(dict(full, condition="clean_full", n_test=len(full_ids)))
    if set(conditions) - {"clean_full"}:
        records.extend(dict(item, n_test=len(ids)) for item in
                       score(predictor, cache, ids, device, [2026], noise_rms(cache, ids, device))
                       if item["condition"] in conditions)
    return records


def run_task(task):
    row, model, seed, archive_path, records = task
    start = time.monotonic()
    filename = f"row{row}_{MODELS[model]}_{seed}.csv"
    dest = DEST / "by_run" / filename
    if dest.exists():
        return f"Verified on final aggregation: {filename}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    missing = set(CONDITIONS) - {item["condition"] for item in records}
    if archive_path:
        summary = ROOT / archive_path
        saved = json.loads(summary.read_text(encoding="utf8"))
        confirm_source(expected_archive_row(row, model), row, saved["train_feeders"])
        if saved["split"] != SPLITS[expected_archive_row(row, model)] or saved["seed"] != seed:
            raise ValueError(f"Archived split or seed mismatch at {summary}")
        predictor = Source(model, seed, summary, CONFIGS)
    else:
        summary, scorer = new_checkpoint(row, model, seed)
        predictor = Predictor(summary, scorer)
    if missing:
        records.extend(dict(item, origin="rescored" if archive_path else "new_source_fit")
                       for item in score_conditions(predictor, row, missing, device))
    digest = checkpoint_digest(summary)
    frame = pd.DataFrame(records).assign(row=row, model=model, seed=seed,
                                         checkpoint=summary.relative_to(ROOT).as_posix(), sha256=digest)
    write_csv(frame[["row", "model", "seed", "condition", "noise_seed", "n_test", *METRICS,
                     "origin", "checkpoint", "sha256"]], dest)
    return f"{filename} finished in {(time.monotonic() - start) / 60:.2f} min"


def make_tasks():
    clean = pd.read_csv(REPORTS / "current_comparison/all_by_seed.csv")
    noisy = pd.read_csv(HISTORICAL / "noise_draws.csv", dtype={"condition": str})
    tasks = []
    for row in SPLITS:
        cohort = json.loads((HISTORICAL / f"cohort_row{row}.json").read_text())
        for model in MODELS:
            source_row = expected_archive_row(row, model)
            for seed in TRAIN_SEEDS:
                records = []
                archive_path = None
                if source_row is not None:
                    source = clean[(clean.row == source_row) & (clean.model == model) & (clean.seed == seed)]
                    archive_path = source.source.item()
                    c = clean[(clean.row == row) & (clean.model == model) & (clean.seed == seed)]
                    for item in c.itertuples():
                        if Path(item.source) != Path(archive_path) or item.n_eval != cohort["n_full"]:
                            raise ValueError(f"Clean checkpoint or cohort mismatch at row {row}, {model}, seed {seed}")
                        records.append(dict(condition="clean_full", noise_seed=None, n_test=item.n_eval,
                                            origin="archive", **{m: getattr(item, m) for m in METRICS}))
                    n = noisy[(noisy.row == row) & (noisy.model == model) & (noisy.seed == seed)
                              & (noisy.noise_seed == 2026)]
                    for item in n.itertuples():
                        if (Path(item.checkpoint) != Path(archive_path) or item.n_test != len(cohort["indices"])
                                or (item.feeder, item.test_fault) != (cohort["feeder"], cohort["fault"])):
                            raise ValueError(f"Gaussian checkpoint or cohort mismatch at row {row}, {model}, seed {seed}")
                        records.append(dict(condition=item.condition, noise_seed=2026, n_test=item.n_test,
                                            origin="archive", **{m: getattr(item, m) for m in METRICS}))
                tasks.append((row, model, seed, archive_path, records))
    return tasks


def summarize(tasks):
    data = pd.concat([pd.read_csv(DEST / "by_run" / f"row{row}_{MODELS[model]}_{seed}.csv",
                                  dtype={"condition": str}) for row, model, seed, *_ in tasks], ignore_index=True)
    expected = pd.MultiIndex.from_product([SPLITS, MODELS, TRAIN_SEEDS, CONDITIONS],
                                          names=["row", "model", "seed", "condition"])
    if not data.set_index(expected.names).index.sort_values().equals(expected.sort_values()):
        raise ValueError("Missing or repeated raw9 result")
    if not np.isfinite(data[list(METRICS)]).all().all():
        raise ValueError("Non-finite raw9 metric")
    for (row, model, seed), run in data.groupby(["row", "model", "seed"]):
        checkpoints = run[["checkpoint", "sha256"]].drop_duplicates()
        if len(checkpoints) != 1:
            raise ValueError(f"Mixed checkpoints at row {row}, {model}, seed {seed}")
        relative_path, digest = checkpoints.iloc[0]
        if checkpoint_digest(ROOT / relative_path) != digest:
            raise ValueError(f"Checkpoint hash changed at {relative_path}")
    for row, group in data.groupby("row"):
        cohort = json.loads((HISTORICAL / f"cohort_row{row}.json").read_text())
        clean = group.condition.eq("clean_full")
        if (not group.loc[clean, "n_test"].eq(cohort["n_full"]).all()
                or not group.loc[~clean, "n_test"].eq(len(cohort["indices"])).all()
                or not group.loc[~clean, "noise_seed"].eq(2026).all()):
            raise ValueError(f"Wrong clean or noisy cohort at row {row}")
    group = data.groupby(["row", "model", "condition", "n_test"])
    summary = group[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary = summary.reset_index()
    write_csv(data, DEST / "by_seed.csv")
    write_csv(summary, DEST / "summary.csv")
    write_paper_table(summary)
    compare_with_fusion(data)
    print("Complete: three raw9 baselines, 168 cells each.", flush=True)


def write_paper_table(summary):
    lines = [
        "# Raw9 baselines on Chen Table 2", "",
        "Values are mean ± sample SD across training seeds 42, 123 and 456. "
        "Top-k and F1 are percentages. BBE and WBE are normalized by feeder diameter. "
        "Clean is evaluated on the full test set. Gaussian conditions use 1,024 scenarios, draw 2026. "
        "Row 4/5 denotes one shared split. GraphSAGE uses full-neighborhood mean aggregation.", "",
        "| Row | Baseline | Condition | N | Top-1 | Top-3 | Top-5 | F1 weighted | BBE norm ↓ | WBE norm ↓ |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    indexed = summary.set_index(["row", "model", "condition"])
    for row in SPLITS:
        for condition in CONDITIONS:
            for model in MODELS:
                item = indexed.loc[(row, model, condition)]
                scores = []
                for metric in METRICS:
                    scale, precision = (1, 5) if metric.endswith("_norm") else (100, 2)
                    mean = item[f"{metric}_mean"] * scale
                    std = item[f"{metric}_std"] * scale
                    scores.append(f"{mean:.{precision}f} ± {std:.{precision}f}")
                label = "Clean" if condition == "clean_full" else f"{condition} dB"
                display = "GATv2 raw9" if model == "GAT raw9" else model
                record = ["4/5" if row == 4 else str(row), display, label, str(int(item.n_test)), *scores]
                lines.append("| " + " | ".join(record) + " |")
    (DEST / "paper_table.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def compare_with_fusion(data):
    study = REPORTS / "peer_noise_transfer"
    shared = pd.read_csv(study / "expert_fusion_shared_source/external_comparison.csv", dtype={"condition": str})
    archive = pd.read_csv(study / "expert_fusion/external_comparison.csv", dtype={"condition": str})
    fusion = pd.concat([shared[shared.row.isin([2, 4, 6])], archive[~archive.row.isin([2, 4, 6])]])
    fusion = fusion[fusion.candidate.eq("fusion")].copy()
    keys = ["row", "condition", "n_test", "metric"]
    averages = data.groupby(["row", "model", "condition", "n_test"])[list(METRICS)].mean().reset_index()
    raw = averages.melt(id_vars=["row", "model", "condition", "n_test"], var_name="metric", value_name="raw_mean")
    raw["direction"] = np.where(raw.metric.str.endswith("_norm"), -1, 1)
    raw["oriented"] = raw.raw_mean * raw.direction
    best = raw.loc[raw.groupby(keys).oriented.idxmax(), [*keys, "model", "raw_mean", "direction"]]
    joined = fusion.merge(best, on=keys, validate="one_to_one")
    if len(joined) != len(SPLITS) * len(CONDITIONS) * len(METRICS):
        raise ValueError("Incomplete matched fusion comparison")
    replace_rival = joined.raw_mean.mul(joined.direction) > joined.rival_mean.mul(joined.direction)
    joined["updated_rival"] = joined.rival.where(~replace_rival, joined.model)
    joined["updated_rival_mean"] = joined.rival_mean.where(~replace_rival, joined.raw_mean)
    joined["updated_margin"] = (joined["mean"] - joined.updated_rival_mean) * joined.direction
    write_csv(joined[[*keys, "mean", "model", "raw_mean", "rival", "rival_mean",
                      "updated_rival", "updated_rival_mean", "updated_margin"]], DEST / "fusion_comparison.csv")
    wins = int(joined.updated_margin.gt(0).sum())
    print(f"Fusion strict wins against expanded roster: {wins}/{len(joined)}.", flush=True)


def schedule(tasks, workers):
    def estimated_work(task):
        row, model, _, archive_path, records = task
        if archive_path:
            return 0.2 * (len(CONDITIONS) - len(records))
        return (2 if model == "GGNN raw9" else 1) * (0.45 if row == 8 else 1)

    batches = [[] for _ in range(workers)]
    costs = [0.] * workers
    for task in sorted(tasks, key=estimated_work, reverse=True):
        worker = min(range(workers), key=costs.__getitem__)
        batches[worker].append(task)
        costs[worker] += estimated_work(task)
    # Finish archived replay and the small LLL pool early, without leaving
    # a single worker with all of the expensive GGNN fits.
    return [sorted(batch, key=estimated_work) for batch in batches]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--shard", type=int, default=0, help="Zero-based worker index")
    parser.add_argument("--check-roster", action="store_true", help="Only show archived/scoring/training counts")
    parser.add_argument("--summarize", action="store_true", help="Validate and combine completed shards")
    args = parser.parse_args()
    tasks = make_tasks()
    fits = sum(not path for _, _, _, path, _ in tasks)
    replay = sum(bool(path) and len(records) < len(CONDITIONS) for _, _, _, path, records in tasks)
    print(f"Roster: {len(tasks)} row/model/seeds, {fits} new fits, {replay} archived checkpoints to rescore.", flush=True)
    if args.check_roster:
        return
    if args.summarize:
        summarize(tasks)
        return
    if not 0 <= args.shard < args.workers:
        parser.error("--shard must be in [0, --workers)")
    for name in ("by_run", "checkpoints"):
        (DEST / name).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.WARNING, format="%(process)d %(levelname)s %(message)s")
    for task in schedule(tasks, args.workers)[args.shard]:
        print(run_task(task), flush=True)
    if args.workers == 1:
        summarize(tasks)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
