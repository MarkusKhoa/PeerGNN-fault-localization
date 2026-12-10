"""Relate target load errors under LL and LLL training to the same LLG angle measurements."""
import numpy as np
import pandas as pd

from run_paper_noise import REPORTS, SPLITS, load_test_dataset


def main():
    study = REPORTS / "peer_noise_transfer"
    run = study / "training/20261129T155544Z"
    ds,_ = load_test_dataset(REPORTS.parent, SPLITS[8])
    batch = ds.feeder_cache("EPRIckt24","LLG").batch
    measurements = []
    for i in ds.grouped_local_indices()["EPRIckt24","LLG"]:
        target = int(batch.targets[i])
        x = batch.features[i]
        if int(x[target,8]) != 2:
            continue
        angle = np.abs(x[:,3]-x[:,7])
        rank = 100*((angle < angle[target]).mean() + .5*(angle == angle[target]).mean())
        measurements.append(dict(local_index=i,target=target,angle_percentile=rank))
    keys = ["local_index","target"]
    load = pd.DataFrame(measurements).set_index(keys)
    for row,label in [(7,"ll"),(8,"lll")]:
        hits = []
        for seed in (42,123,456):
            saved = pd.read_csv(run/f"peer_linear_row{row}/seed_{seed}/tables/per_scenario.csv")
            saved = saved[saved.true_type==2].set_index(keys)
            if not saved.index.sort_values().equals(load.index.sort_values()):
                raise ValueError("Clean event keys differ from the signal cohort")
            hits.append(saved.top1)
        load[label] = pd.concat(hits,axis=1).mean(axis=1)
    load = load.reset_index()
    load["gain"] = load.ll - load.lll
    load["angle_group"] = pd.cut(load.angle_percentile,[-1,90,99,100],
                                 labels=["at_or_below_p90","p90_to_p99","above_p99"])
    signal = pd.read_csv(REPORTS/"fault_transfer/angle-study/tables/04_rank_events.csv")
    load = load.merge(signal[signal.test_fault=="LLG"][keys+["current_rise","voltage_sag"]],on=keys,
                      how="left",validate="one_to_one")
    if load[["angle_percentile","current_rise","voltage_sag","ll","lll"]].isna().any().any():
        raise ValueError("Missing signal or model outcome")
    load["extreme_current"] = load.current_rise>99
    load.to_csv(study/"load_angle_target_events.csv",index=False)
    results = []
    for current,group in [("all",load),("above_p99",load[load.extreme_current]),
                          ("at_or_below_p99",load[~load.extreme_current])]:
        for angle,g in group.groupby("angle_group",observed=True):
            results.append(dict(current_group=current,angle_group=angle,events=len(g),
                                locations=g.target.nunique(),mean_angle=g.angle_percentile.mean(),
                                ll_top1=g.ll.mean(),lll_top1=g.lll.mean(),gain_pp=100*g.gain.mean()))
    pd.DataFrame(results).to_csv(study/"load_angle_target_strata.csv",index=False)
    compare_within_location(load, study)


def compare_within_location(load, study):
    subset=load[load.angle_group.isin(["at_or_below_p90","above_p99"])]
    means=subset.groupby(["target","angle_group"],observed=True).gain.mean().unstack().dropna()
    diff=means["at_or_below_p90"]-means["above_p99"]
    rng=np.random.default_rng(38211)
    resamples=rng.choice(diff.to_numpy(),size=(5000,len(diff)),replace=True).mean(axis=1)
    lower,upper=np.quantile(resamples,[.025,.975])
    pd.DataFrame([dict(locations=len(diff),low_angle_gap_pp=100*means["at_or_below_p90"].mean(),
        high_angle_gap_pp=100*means["above_p99"].mean(),difference_pp=100*diff.mean(),lower_pp=100*lower,
        upper_pp=100*upper)]).to_csv(study/"load_angle_within_location.csv",index=False)


if __name__=="__main__":
    main()
