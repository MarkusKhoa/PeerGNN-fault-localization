"""Pair archived clean predictions by fault event, then stratify by physical signal rank."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main():
    catalog = pd.read_csv(REPORTS / "current_comparison/all_by_seed.csv")
    ranks = pd.read_csv(REPORTS / "fault_transfer/angle-study/tables/04_rank_events.csv")
    output = []
    for row, backbone in [(4, "GraphSAGE f43"), (7, "GraphSAGE f43"), (8, "GAT f43")]:
        for seed in (42, 123, 456):
            record = catalog.query("row == @row and model == @backbone and seed == @seed").iloc[0]
            baseline = pd.read_csv((ROOT / record.source).parent / "tables/per_scenario.csv")
            peer = pd.read_csv(REPORTS / f"peer_path_fit/20261128T043940265096Z/scoring/row{row}_parent_{seed}.csv")
            pair = baseline.merge(peer.query("condition == 'clean'")[["scenario", "target", "top1"]], on=["scenario", "target"], validate="one_to_one", suffixes=("_base", "_peer"))
            assert len(pair) == len(baseline) == record.n_eval
            if row in (7, 8):
                pair = pair.merge(ranks.query("test_fault == 'LLG'"), on=["local_index", "target"], validate="one_to_one")
                assert len(pair) == len(baseline)
            pair["depth_quartile"] = pd.qcut(pair.true_depth, 4, duplicates="drop").astype(str)
            columns = ["depth_quartile", "true_type"]
            for signal in ("voltage_sag", "current_rise"):
                if signal in pair:
                    pair[signal] = pd.cut(pair[signal], [-1, 50, 90, 99, 101]).astype(str)
                    columns.append(signal)
            for column in columns:
                for level, group in pair.groupby(column):
                    output.append(dict(row=row, seed=seed, baseline=backbone, feature=column, level=level, events=len(group), peer_top1=group.top1_peer.mean(), baseline_top1=group.top1_base.mean(), peer_only=((group.top1_peer==1)&(group.top1_base==0)).sum(), baseline_only=((group.top1_base==1)&(group.top1_peer==0)).sum()))
    result = pd.DataFrame(output)
    result.to_csv(REPORTS / "peer_noise_transfer/paired_clean.csv", index=False)
    result["gap_pp"] = 100 * (result.peer_top1 - result.baseline_top1)
    print(result.groupby(["row","feature","level"]).agg(events=("events","first"), gap_pp=("gap_pp","mean")).round(1).to_string())


if __name__ == "__main__":
    main()
