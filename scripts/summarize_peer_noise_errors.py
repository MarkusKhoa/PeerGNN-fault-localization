"""Compare event-matched noise errors by clean physical signal and fault depth."""
from pathlib import Path

import numpy as np
import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"
OUTPUT = REPORTS / "peer_noise_transfer"
RIVALS = {4: ["GAT raw9", "GraphSAGE f43"], 7: ["GraphSAGE f43","GGNN f43"], 8: ["GAT f43","GraphSAGE f43"]}
KEY = ["scenario", "target", "draw", "db"]


def load_events(row, model, seed, archive, audit):
    frame = pd.read_csv(OUTPUT / "events" / f"row{row}_{model}_{seed}.csv")
    if frame.duplicated(KEY).any():
        raise ValueError(f"Repeated events for {row}, {model}, {seed}")
    expected = archive[(archive.row == row) & (archive.model == model) & (archive.seed == seed)]
    frame["hit"] = frame.predicted == frame.target
    for db, group in frame.groupby("db"):
        saved = expected[expected.condition == str(db)].iloc[0]
        audit.append(dict(row=row, model=model, seed=seed, db=db, events=len(group),
                          excess_hits=(group.hit.mean()-saved.top1)*len(group),
                          excess_hops=(group.hops.mean()-171*saved.bbe_norm)*len(group)))
        if len(group) != saved.n_test:
            raise ValueError(f"Replay mismatch for {row}, {model}, {seed}, {db}")
    return frame


def main():
    archive = pd.read_csv(REPORTS / "paper_noise/results/by_seed.csv")
    catalog = pd.read_csv(REPORTS / "current_comparison/all_by_seed.csv")
    signals = pd.read_csv(REPORTS / "fault_transfer/angle-study/tables/04_rank_events.csv")
    signals = signals.query("test_fault == 'LLG'").rename(columns={"local_index":"scenario"})
    records = []
    audit = []
    for row, rivals in RIVALS.items():
        source = catalog[(catalog.row == row) & (catalog.model == "GraphSAGE f43")].iloc[0]
        events = pd.read_csv((REPORTS.parent / source.source).parent / "tables/per_scenario.csv")
        cuts = np.unique(events.true_depth.quantile([0, .25, .5, .75, 1]).values)
        events["depth_group"] = pd.cut(events.true_depth, cuts, include_lowest=True).astype(str)
        features = ["depth_group", "true_type"]
        if row in (7, 8):
            events = events.merge(signals, on=["scenario","target"],validate="one_to_one")
            events["current_rise_above_p99"] = events.current_rise > 99
            features.append("current_rise_above_p99")
        for seed in (42,123,456):
            peer = load_events(row,"PeerGNN no-depth + Gaussian",seed,archive,audit)
            for rival in rivals:
                base = load_events(row,rival,seed,archive,audit)
                pairs = peer.merge(base,on=KEY,validate="one_to_one",suffixes=("_peer","_base"))
                pairs = pairs.merge(events[["scenario","target",*features]],on=["scenario","target"],validate="many_to_one")
                if len(pairs) != len(peer) or len(peer) != len(base):
                    raise ValueError("Missing paired observations")
                for feature in features:
                    groups = pairs.groupby(["db",feature]).agg(n=("scenario","size"), peer_top1=("hit_peer","mean"), baseline_top1=("hit_base","mean"),peer_bbe=("hops_peer","mean"),baseline_bbe=("hops_base","mean")).reset_index()
                    records.append(groups.rename(columns={feature:"level"}).assign(feature=feature,seed=seed,row=row,baseline=rival))
    pd.DataFrame(audit).drop_duplicates().to_csv(OUTPUT / "noise_replay_audit.csv", index=False)
    pd.concat(records).to_csv(OUTPUT / "paired_noise.csv",index=False)


if __name__ == "__main__":
    main()
