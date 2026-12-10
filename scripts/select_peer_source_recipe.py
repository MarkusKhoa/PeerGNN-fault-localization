"""Select inference settings by refitting all experts inside source-only feeder folds."""
import argparse
import json
import logging
from dataclasses import replace

import pandas as pd
import torch

from run_paper_noise import METRICS, REPORTS, ROOT, SPLITS, load_test_dataset, noise_rms, score
from data.splits import SplitSpec
from models.proposed.peer_expert_fusion import PeerExpertFusion
from training.dataset import split_train_val
from training.experiment import load_experiment
from training.run import run_one_experiment


ARMS = ("adjusted", "fusion", "agreement", "agreement_hop")
SEEDS = (42, 123, 456)
CONDITIONS = ("clean", "40", "30", "20")
STUDY = REPORTS / "peer_noise_transfer"


class Predictor:
    def __init__(self, model, name):
        self.model = model
        self.summary = name

    def load(self, device):
        return lambda x, edges: self.model.encode(x, edges).cpu().numpy()


def expert_specs(row):
    # Identical training recipes for every source pool; run_one_experiment gets the
    # actual fold explicitly. Read configurations only, never checkpoint or score tables.
    linear = load_experiment(STUDY / "configs/peer_linear_row9.yaml")
    clean = load_experiment(ROOT / "configs/experiments/contrast_gnn_nodepth_row9.yaml")
    gaussian = load_experiment(REPORTS / "paper_noise/configs/peergnn_gaussian_row9.yaml")
    return [replace(spec, split=SPLITS[row]) for spec in (linear, clean, gaussian)]


def fit_fold(config, spec, split, train, held, seed, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    from models.baselines.factory import build_scorer
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["fold"] != split.name or saved["seed"] != seed or saved["train"] != sorted(train.feeders()):
            raise ValueError(f"Invalid fold checkpoint {path}")
        model = build_scorer(spec, seed=seed, overrides=saved["selected"])
        model.load_state_dict(saved["weights"])
        return model
    # Grid and early stopping use an inner split drawn only from train.
    result, model = run_one_experiment(config, spec, split,
                                       logging.getLogger("source_cv"), seed=seed, train_data=train, eval_data=held)
    torch.save(dict(weights=model.state_dict(), selected=result.selected, fold=split.name, seed=seed,
                    train=sorted(train.feeders())), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return model


def run(row):
    pool, config = load_test_dataset(ROOT, SPLITS[row], role="train")
    groups = pool.grouped_local_indices()
    faults = {fault for _, fault in groups}
    if len(faults) != 1:
        raise ValueError("Expected a single permitted source fault")
    fault = next(iter(faults))
    feeders = sorted(pool.feeders())
    out = STUDY / "source_feeder_cv" / f"row{row}"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = []
    for feeder in feeders:
        train, held = split_train_val(pool, fraction=.2, seed=0, mode="feeder", val_feeders=(feeder,),
                                      forbidden_feeders=("EPRIckt24", "DISCOp21"))
        split = SplitSpec(f"source_row{row}_{feeder}", tuple(sorted(train.feeders())), (feeder,), (fault,))
        ids = held.grouped_local_indices()[(feeder, fault)]
        cache = held.feeder_cache(feeder, fault)
        rms = noise_rms(cache, ids, device)
        for seed in SEEDS:
            folder = out / feeder / str(seed)
            path = folder / "scores.csv"
            if not path.exists():
                print(f"Source fold {split.name}, seed {seed}, held events {len(ids)}", flush=True)
                models = [fit_fold(config, spec, split, train, held, seed, folder / f"{name}.pt")
                          for name, spec in zip(("linear", "clean", "gaussian"), expert_specs(row))]
                fusion = PeerExpertFusion(*models).to(device).eval()
                rows = []
                for arm in ARMS:
                    fusion.agreement_gate = arm in ("agreement", "agreement_hop")
                    fusion.hop_penalty = arm == "agreement_hop"
                    predictor = Predictor(fusion.adjusted if arm == "adjusted" else fusion, arm)
                    for record in score(predictor, cache, ids, device, [2026], rms):
                        rows.append(dict(record, arm=arm, feeder=feeder, seed=seed, n=len(ids)))
                pd.DataFrame(rows).to_csv(path.with_suffix(".tmp"), index=False)
                path.with_suffix(".tmp").replace(path)
            records.append(pd.read_csv(path, dtype={"condition": str}))
    table = pd.concat(records)
    keys = ["feeder", "seed", "condition", "arm"]
    expected = pd.MultiIndex.from_product([feeders, SEEDS, CONDITIONS, ARMS], names=keys)
    indexed = table.set_index(keys)
    if not indexed.index.sort_values().equals(expected.sort_values()) or indexed[list(METRICS)].isna().any().any():
        raise ValueError("Incomplete source folds")
    ranks = indexed[list(METRICS)].copy()
    for metric in METRICS:
        ranks[metric] = indexed.groupby(level=keys[:-1])[metric].rank(ascending=metric.endswith("_norm"))
    mean_rank = ranks.groupby(level="arm").mean().mean(axis=1)
    winner = min(ARMS, key=mean_rank.get)
    (out / "selection.json").write_text(json.dumps(dict(selected=winner, mean_rank=mean_rank.to_dict(),
        source_fault=fault, feeders=feeders, seeds=SEEDS), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, choices=(2, 3, 7, 8, 9), required=True)
    torch.set_num_threads(2)
    for source_row in parser.parse_args().rows:
        run(source_row)
