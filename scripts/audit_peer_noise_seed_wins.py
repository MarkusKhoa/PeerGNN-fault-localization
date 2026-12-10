"""Compare each denoised linear checkpoint to the best reference at the same training seed."""
import pandas as pd

from summarize_peer_noise_candidates import ROOT, STUDY, METRICS


def compare(row, draw, references, candidate):
    expected = pd.MultiIndex.from_product([[20,30,40],[42,123,456]], names=["db","seed"])
    candidate = candidate.set_index(["db","seed"])
    if not candidate.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete candidate seeds or SNRs")
    for _,group in references.groupby("model"):
        if not group.set_index(["db","seed"]).index.sort_values().equals(expected.sort_values()):
            raise ValueError("Incomplete baseline")
    rows = []
    for (db,seed), group in references.groupby(["db","seed"]):
        for metric in METRICS:
            values = group.set_index("model")[metric]
            leader = values.idxmin() if metric.endswith("norm") else values.idxmax()
            peer = candidate.at[(db,seed),metric]
            margin = (values[leader]-peer) if metric.endswith("norm") else (peer-values[leader])
            rows.append(dict(row=row,draw=draw,db=db,seed=seed,metric=metric,peer=peer,
                             leader=leader,baseline=values[leader],margin=margin))
    return rows


def main():
    archive = pd.read_csv(ROOT/"paper_noise/results/by_seed.csv")
    archive = archive[archive.condition.isin(["20","30","40"]) &
                      ~archive.model.str.startswith(("PeerGNN","PeerRerank"))].copy()
    archive["db"] = archive.condition.astype(int)
    results = []
    for row in (7,8,9):
        original = pd.concat([pd.read_csv(STUDY/f"linear_denoised/row{row}_{db}_2026.csv") for db in (20,30,40)])
        results.extend(compare(row,2026,archive[archive.row==row],original.rename(columns={"condition":"db"})))
        if row == 9:
            continue
        fresh_models = ("GAT f43","GraphSAGE f43","GGNN f43")
        paths = [STUDY/f"confirmation/row{row}_{name}_{seed}.csv" for name in fresh_models for seed in (42,123,456)]
        if not all(path.exists() for path in paths):
            continue
        controls = pd.concat([pd.read_csv(path) for path in paths])
        controls = controls[controls.condition!="clean"].copy()
        controls["db"] = controls.condition.astype(int)
        for draw in (2027,2028):
            fresh = pd.concat([pd.read_csv(STUDY/f"linear_denoised_confirmation/row{row}_{db}_{draw}.csv")
                               for db in (20,30,40)])
            results.extend(compare(row,draw,controls[controls.noise_seed==draw],fresh.rename(columns={"condition":"db"})))
    pd.DataFrame(results).to_csv(STUDY/"denoised_same_seed_leaders.csv",index=False)


if __name__=="__main__":
    main()
