"""Summarize paired training seeds separately for each fresh noise draw."""
import argparse
import pandas as pd

from summarize_peer_noise_candidates import STUDY, METRICS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row",type=int,choices=(7,8),default=7)
    row = parser.parse_args().row
    paths = (STUDY / "confirmation").glob(f"row{row}_*.csv")
    scores = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    scores = scores[scores.condition != "clean"]
    models = ["PeerGNN linear", "GGNN f43", "GraphSAGE f43", "GAT f43"]
    keys = ["noise_seed", "condition", "model", "seed"]
    expected = pd.MultiIndex.from_product([[2027, 2028], ["20", "30", "40"], models,
                                           [42, 123, 456]], names=keys)
    indexed = scores.set_index(keys)
    if not indexed.index.is_unique or not indexed.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete or repeated noise-draw comparisons")
    if indexed[list(METRICS)].isna().any().any():
        raise ValueError("Incomplete metrics")
    means = scores.groupby(keys[:3])[list(METRICS)].mean()
    rows = []
    for (draw, db), group in means.groupby(level=[0, 1]):
        group = group.droplevel([0, 1])
        for metric in METRICS:
            rivals = group.loc[models[1:], metric]
            lower = metric.endswith("norm")
            leader = rivals.idxmin() if lower else rivals.idxmax()
            peer = group.at[models[0], metric]
            margin = (rivals[leader] - peer) if lower else (peer - rivals[leader])
            rows.append(dict(draw=int(draw), db=int(db), metric=metric, linear=peer,
                             leader=leader, baseline=rivals[leader], margin=margin))
    summary = pd.DataFrame(rows)
    summary.to_csv(STUDY / f"row{row}_confirmation.csv", index=False)
    denoised = list((STUDY/"linear_denoised_confirmation").glob(f"row{row}_*.csv"))
    if denoised:
        scores = pd.concat([pd.read_csv(path) for path in denoised], ignore_index=True)
        keys = ["draw","condition","seed"]
        expected = pd.MultiIndex.from_product([[2027,2028],[20,30,40],[42,123,456]],names=keys)
        if not scores.set_index(keys).index.sort_values().equals(expected.sort_values()):
            raise ValueError("Incomplete denoised confirmation")
        means = scores.groupby(keys[:2])[list(METRICS)].mean()
        summary["denoised"] = [means.at[(r.draw,r.db),r.metric] for r in summary.itertuples()]
        summary["denoised_margin"] = (summary.denoised - summary.baseline) * summary.metric.map(
            lambda metric: -1 if metric.endswith("norm") else 1)
        summary.to_csv(STUDY/f"row{row}_denoised_confirmation.csv",index=False)


if __name__ == "__main__":
    main()
