"""Paired row-7 Top-1 differences, resampling fault locations across the fixed cohort."""
from pathlib import Path

import numpy as np
import pandas as pd


REPORTS = Path(__file__).resolve().parents[1] / "reports"
ROOT = REPORTS / "peer_noise_transfer"
KEY = ["scenario", "target", "draw", "db"]


def read_hits(name, seed):
    path = ROOT / "events" / f"row7_{name}_{seed}.csv"
    events = pd.read_csv(path).set_index(KEY).sort_index()
    if not events.index.is_unique:
        raise ValueError(f"Duplicate event keys in {path}")
    return events.predicted.eq(events.index.get_level_values("target")).astype(float)


def summarize(group):
    clusters = group.groupby("target").delta.agg(["sum", "count"])
    rng = np.random.default_rng(2026)
    sums, counts = clusters["sum"].to_numpy(), clusters["count"].to_numpy()
    draws = []
    for _ in range(20):
        sample = rng.integers(len(clusters), size=(250, len(clusters)))
        draws.extend(sums[sample].sum(axis=1) / counts[sample].sum(axis=1))
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(events=len(group), locations=len(clusters), gain_pp=100*group.delta.mean(),
                lower_pp=100*low, upper_pp=100*high)


def main():
    signals = pd.read_csv(REPORTS / "fault_transfer/angle-study/tables/04_rank_events.csv")
    signals = signals.query("test_fault == 'LLG'").rename(columns={"local_index": "scenario"})
    rows = []
    for baseline in ["GGNN f43", "GraphSAGE f43", "PeerGNN no-depth + Gaussian"]:
        diffs = []
        for seed in [42, 123, 456]:
            linear, rival = read_hits("PeerGNN linear", seed), read_hits(baseline, seed)
            if not linear.index.equals(rival.index) or (diffs and not linear.index.equals(diffs[0].index)):
                raise ValueError("Event or seed mismatch")
            diffs.append(linear - rival)
        paired = pd.concat(diffs, axis=1).mean(axis=1).rename("delta").reset_index()
        paired = paired.merge(signals[["scenario", "target", "current_rise"]], how="left",
                              on=["scenario", "target"], validate="many_to_one")
        if paired.current_rise.isna().any():
            raise ValueError("Missing physical signal")
        for db, group in paired.groupby("db"):
            if len(group) != 1024:
                raise ValueError("Incomplete noise cohort")
            high = group.current_rise > 99
            for label, subset in [("all", group), ("above_p99", group[high]), ("at_or_below_p99", group[~high])]:
                rows.append(dict(baseline=baseline, db=db, current_rise=label, **summarize(subset)))
    pd.DataFrame(rows).to_csv(ROOT / "row7_linear_paired_top1.csv", index=False)


if __name__ == "__main__":
    main()
