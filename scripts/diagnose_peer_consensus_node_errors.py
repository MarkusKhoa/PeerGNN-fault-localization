"""Contrast the true node with a shared incorrect prediction on clean row 9."""
import numpy as np
import pandas as pd

from run_paper_noise import REPORTS, SPLITS, load_test_dataset


def main():
    root = REPORTS / "peer_noise_transfer"
    dataset, _ = load_test_dataset(REPORTS.parent, SPLITS[9])
    batch = dataset.feeder_cache("EPRIckt24", "LLL").batch
    paths = [root / "training/20261129T160309Z/peer_linear_row9",
             REPORTS / "paper_noise/training/20261127T055843Z/peergnn_gaussian_row9"]
    results = []
    for seed in (42, 123, 456):
        tables = [pd.read_csv(path / f"seed_{seed}/tables/per_scenario.csv").set_index("local_index").sort_index()
                  for path in paths]
        linear, periodic = tables
        if (not np.array_equal(linear.index, np.arange(len(batch.targets))) or
                not linear.index.equals(periodic.index) or not linear.target.equals(periodic.target) or
                not np.array_equal(linear.target, batch.targets)):
            raise ValueError("Clean node predictions and sensor snapshots use different events")
        rows = linear[(linear.pred == periodic.pred) & (linear.pred != linear.target)]
        for i, row in rows.iterrows():
            x = batch.features[i]
            t, p = int(row.target), int(row.pred)
            record = dict(seed=seed, event=i, target=t, predicted=p, hops=int(row.hop_error),
                          same_device_type=bool(x[t,8] == x[p,8]))
            for name, after, before, absolute in [
                    ("current_rise",0,4,False), ("voltage_sag",6,2,False),
                    ("voltage_angle_change",3,7,True), ("current_angle_change",1,5,True)]:
                delta = x[[t,p],after] - x[[t,p],before]
                if absolute:
                    delta = np.abs(delta)
                record[name] = int(np.sign(delta[0]-delta[1]))
            results.append(record)
    pd.DataFrame(results).to_csv(root / "row9_consensus_node_features.csv",index=False)


if __name__ == "__main__":
    main()
