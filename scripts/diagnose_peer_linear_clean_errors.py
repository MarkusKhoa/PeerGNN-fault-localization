"""Pair clean errors of the linear backbone with the reference having the best mean Top-1."""
from pathlib import Path

import numpy as np
import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"
ROOT = REPORTS / "peer_noise_transfer"
KEY = ["scenario","target"]


def main():
    catalog = pd.read_csv(REPORTS/"current_comparison/all_by_seed.csv")
    signals = pd.read_csv(REPORTS/"fault_transfer/angle-study/tables/04_rank_events.csv")
    signals = signals.rename(columns={"local_index":"scenario"})
    strata, confusions = [], []
    for row, run, fault in [(7,"20261129T155544Z","LLG"),(8,"20261129T155544Z","LLG"),(9,"20261129T160309Z","LLL")]:
        candidates = catalog[(catalog.row == row) & ~catalog.family.isin(["PeerGNN","PeerRerank"])]
        leader = candidates.groupby("model").top1.mean().idxmax()
        ref = candidates[candidates.model == leader]
        for r in ref.itertuples():
            linear_dir = ROOT/f"training/{run}/peer_linear_row{row}/seed_{r.seed}/tables"
            peer = pd.read_csv(linear_dir/"per_scenario.csv")
            baseline = pd.read_csv((REPORTS.parent/r.source).parent/"tables/per_scenario.csv")
            pairs = peer.merge(baseline[KEY+["pred","top1","rank_true","hop_error"]],on=KEY,
                               suffixes=("","_base"),validate="one_to_one")
            pairs = pairs.merge(signals[signals.test_fault==fault],on=KEY,validate="one_to_one")
            if len(pairs) != len(peer) or len(pairs) != r.n_eval:
                raise ValueError("Missing matched events")
            pairs["win"] = (pairs.top1==1) & (pairs.top1_base==0)
            pairs["loss"] = (pairs.top1==0) & (pairs.top1_base==1)
            pairs["loss_top3"] = pairs.loss & (pairs.rank_true<=3)
            pairs["win_top3_base"] = pairs.win & (pairs.rank_true_base<=3)
            pairs["loss_other_type"] = pairs.loss & (pairs.pred_type!=pairs.true_type)
            pairs["loss_within_1hop"] = pairs.loss & (pairs.hop_error<=1)
            pairs["loss_far"] = pairs.loss & (pairs.hop_error>10)
            pairs["sig"] = np.select(
                [(pairs.current_rise>99)&(pairs.voltage_sag>99),pairs.current_rise>99,pairs.voltage_sag>99],
                ["both","current_only","sag_only"],default="neither")
            pairs["all"] = "all"
            for fields in [["all"],["true_type"],["sig"],["true_type","sig"]]:
                for levels,g in pairs.groupby(fields):
                    strata.append(dict(row=row,seed=r.seed,leader=leader,feature="+".join(fields),
                        level="/".join(map(str,levels)),events=len(g),locations=g.target.nunique(),
                        peer_hits=int(g.top1.sum()),base_hits=int(g.top1_base.sum()),
                        **{k:int(g[k].sum()) for k in ["win","loss","loss_top3","win_top3_base",
                                                        "loss_other_type","loss_within_1hop","loss_far"]}))
            counts = pairs[pairs.loss].groupby(["true_type","pred_type"]).size().reset_index(name="cases")
            confusions.append(counts.assign(row=row,seed=r.seed,baseline=leader))
    pd.DataFrame(strata).to_csv(ROOT/"linear_clean_strata.csv",index=False)
    pd.concat(confusions).to_csv(ROOT/"linear_clean_loss_types.csv",index=False)


if __name__ == "__main__":
    main()
