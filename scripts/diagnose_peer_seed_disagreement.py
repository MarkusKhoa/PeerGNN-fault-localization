"""Compare equal-cost three-seed votes and model disagreement on archived clean events."""
from pathlib import Path

import numpy as np
import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"
STUDY = REPORTS / "peer_noise_transfer"
SEEDS = (42,123,456)
KEY = ["scenario","target"]


def analyze(paths):
    votes = []
    for path in paths:
        df = pd.read_csv(path, usecols=KEY+["pred"]).set_index(KEY).sort_index()
        if not df.index.is_unique or (votes and not df.index.equals(votes[0].index)):
            raise ValueError(f"Mismatched events in {path}")
        votes.append(df.pred)
    predictions = pd.concat(votes,axis=1).to_numpy()
    targets = votes[0].index.get_level_values("target").to_numpy()
    hits = predictions == targets[:,None]
    a,b,c = predictions.T
    ties = (a!=b) & (b!=c) & (a!=c)
    majority = np.where(a==b,a,np.where(a==c,a,b))
    vote_top1 = np.where(ties, hits.mean(axis=1), majority==targets)
    return dict(n=len(hits), seed_mean=hits.mean(), unanimous=((a==b)&(b==c)).mean(),
                all_different=ties.mean(), vote_top1=vote_top1.mean(),
                any_correct=hits.any(axis=1).mean(), all_wrong=(~hits.any(axis=1)).mean())


def main():
    catalog = pd.read_csv(REPORTS/"current_comparison/all_by_seed.csv")
    records = []
    for row, run in [(7,"20261129T155544Z"),(8,"20261129T155544Z"),(9,"20261129T160309Z")]:
        candidates = {"PeerGNN linear":[STUDY/f"training/{run}/peer_linear_row{row}/seed_{s}/tables/per_scenario.csv"
                                        for s in SEEDS]}
        controls = catalog[(catalog.row == row) & catalog.model.isin(["GGNN f43","GAT f43","GraphSAGE f43"])]
        for model, group in controls.groupby("model"):
            if set(group.seed)!=set(SEEDS) or len(group)!=3:
                raise ValueError(f"Missing seeds for {model}")
            candidates[model]=[(REPORTS.parent / f).parent / "tables/per_scenario.csv"
                               for f in group.sort_values("seed").source]
        for model, paths in candidates.items():
            records.append(dict(row=row, model=model, **analyze(paths)))
    pd.DataFrame(records).to_csv(STUDY/"clean_seed_disagreement.csv",index=False)


if __name__ == "__main__":
    main()
