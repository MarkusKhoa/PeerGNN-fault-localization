"""Pair row-4/5 noise errors with clean fault signatures and feeder depth."""
import json

import numpy as np
import pandas as pd

from run_paper_noise import PEER, REPORTS, SPLITS, load_test_dataset


def main():
    root = REPORTS / "peer_noise_transfer"
    cohort = json.loads((REPORTS / "paper_noise/results/cohort_row4.json").read_text())
    ds, _ = load_test_dataset(REPORTS.parent, SPLITS[4])
    cache = ds.feeder_cache(cohort["feeder"], cohort["fault"])
    catalog = pd.read_csv(REPORTS / "current_comparison/all_by_seed.csv")
    example = catalog.query("row == 4 and model == 'GraphSAGE f43'").iloc[0]
    event_path = (REPORTS.parent / example.source).parent / "tables/per_scenario.csv"
    depth = pd.read_csv(event_path)[["scenario", "target", "true_depth", "true_type"]]
    rows = []
    for i in cohort["indices"]:
        x = cache.batch.features[i]
        target = cache.batch.targets[i]
        signals = {"current_rise": x[:, 0]-x[:, 4], "voltage_sag": x[:, 6]-x[:, 2],
                   "abs_voltage_angle_change": np.abs(x[:, 3]-x[:, 7])}
        row = dict(scenario=i, target=target)
        for name, v in signals.items():
            row[name] = (np.count_nonzero(v < v[target]) + .5*np.count_nonzero(v == v[target])) / len(v)
        rows.append(row)
    signals = pd.DataFrame(rows).merge(depth, on=["scenario", "target"], validate="one_to_one")
    if len(signals) != len(cohort["indices"]):
        raise ValueError("Missing clean fault signature")
    keys = ["scenario", "target", "draw", "db"]
    archive = pd.read_csv(REPORTS/"paper_noise/results/by_seed.csv")
    eligible = archive[(archive.row==4) & ~archive.model.str.startswith(("PeerGNN", "PeerRerank"))]
    refs = eligible.groupby(["condition","model"]).top1.mean().unstack().idxmax(axis=1)
    changes = []
    for db in cohort["snr_db"]:
        rival = refs[str(db)]
        for seed in (42, 123, 456):
            def hits(model):
                df = pd.read_csv(root/"events"/f"row4_{model}_{seed}.csv")
                df = df[df.db == db].copy()
                return df.set_index(keys).predicted.eq(df.set_index(keys).index.get_level_values("target")).astype(int)
            peer, other = hits(PEER), hits(rival)
            if not peer.index.equals(other.index):
                raise ValueError("Replay cohort mismatch")
            changes.append((peer-other).rename("delta").reset_index().assign(rival=rival,seed=seed))
    scored = pd.concat(changes).groupby(keys+["rival"],as_index=False).delta.mean()
    scored = scored.merge(signals,on=["scenario","target"],validate="many_to_one")
    if len(scored) != len(cohort["indices"])*len(cohort["snr_db"]):
        raise ValueError("Incomplete score pairing")
    results = []
    for name in ["current_rise","voltage_sag","abs_voltage_angle_change"]:
        scored["level"] = pd.cut(scored[name],[-1,.9,.99,1], labels=["<=p90","p90-p99",">p99"])
        for (db, rival, level), group in scored.groupby(["db","rival","level"],observed=True):
            results.append(dict(db=db, rival=rival, signal=name, level=level, events=len(group),
                                locations=group.target.nunique(), gain_pp=100*group.delta.mean(),
                                net_hits=group.delta.sum(), mean_depth=group.true_depth.mean()))
    pd.DataFrame(results).to_csv(root/"row4_signal_errors.csv",index=False)
    joint = scored.assign(extreme_sag=scored.voltage_sag > .99, extreme_current=scored.current_rise > .99)
    strata = joint.groupby(["db","rival","true_type","extreme_sag","extreme_current"])
    output = strata.agg(events=("scenario","size"), locations=("target","nunique"),
                        gap=("delta","mean"), net_hits=("delta","sum"), mean_depth=("true_depth","mean"))
    output.assign(gain_pp=100*output.gap).drop(columns="gap").to_csv(root/"row4_joint_errors.csv")


if __name__ == "__main__":
    main()
