"""Verify a finished source selection and report all four arms with equal feeder weight."""
import argparse
import json

import numpy as np
import pandas as pd

from select_peer_source_recipe import ARMS, CONDITIONS, METRICS, SEEDS, STUDY


def summarize(row):
    root = STUDY / "source_feeder_cv"
    out = root / f"row{row}"
    cohorts = pd.read_csv(root / "source_fold_cohorts.csv")
    counts = cohorts[(cohorts.row == row) & (cohorts.eligible_events > 0)].set_index("feeder").eligible_events
    selection = json.loads((out / "selection.json").read_text())
    if set(selection["feeders"]) != set(counts.index) or tuple(selection["seeds"]) != SEEDS:
        raise ValueError("Unexpected selection cohort")
    frames = []
    index = pd.MultiIndex.from_product([ARMS, CONDITIONS], names=["arm", "condition"])
    for feeder, n in counts.items():
        for seed in SEEDS:
            path = out / feeder / str(seed) / "scores.csv"
            table = pd.read_csv(path, dtype={"condition": str}).set_index(index.names)
            if not table.index.sort_values().equals(index.sort_values()):
                raise ValueError(f"Incomplete or duplicated arm-condition pairs in {path}")
            table = table.reset_index()
            noisy = table.condition != "clean"
            if not (table.n.eq(n).all() and table.seed.eq(seed).all() and table.feeder.eq(feeder).all()
                    and table.loc[noisy, "noise_seed"].eq(2026).all() and table.loc[~noisy, "noise_seed"].isna().all()
                    and np.isfinite(table[list(METRICS)]).all().all()):
                raise ValueError(f"Invalid scores or cohort in {path}")
            frames.append(table)
    data = pd.concat(frames, ignore_index=True)
    metrics = list(METRICS)
    oriented = data[metrics].copy()
    oriented[["bbe_norm", "wbe_norm"]] *= -1
    ranks = oriented.groupby([data.feeder, data.seed, data.condition]).rank(ascending=False)
    rank_by_feeder = ranks.mean(axis=1).groupby([data.feeder, data.arm]).mean().unstack().loc[:, list(ARMS)]
    overall = rank_by_feeder.mean()
    if not np.allclose(overall, [selection["mean_rank"][a] for a in ARMS], atol=1e-12, rtol=0):
        raise ValueError("Rank differs from the frozen selector")
    if min(ARMS, key=overall.get) != selection["selected"]:
        raise ValueError("Selected arm differs from the frozen selector")

    # Average seeds inside each feeder before pooling, irrespective of feeder size.
    by_feeder = data.groupby(["feeder", "arm", "condition"])[metrics].mean()
    summary = by_feeder.groupby(["arm", "condition"]).mean().reindex(index)
    summary.to_csv(out / "source_comparison.csv")
    rank_by_feeder.to_csv(out / "rank_by_feeder.csv")
    print("Source selection:", selection["selected"])
    print(overall.to_string())
    print("Top-1 (%), averaged equally across feeders")
    print((100 * summary.top1.unstack().loc[list(ARMS), list(CONDITIONS)]).round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row", type=int, choices=(2, 3, 7, 8, 9), required=True)
    summarize(parser.parse_args().row)
