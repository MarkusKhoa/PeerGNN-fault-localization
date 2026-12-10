"""Compare linear and periodic Gaussian PeerGNN on identical LLG-to-LLL events."""
import json

import pandas as pd

from compare_peer_linear_events import REPORTS, ROOT, summarize


def main():
    signals = pd.read_csv(REPORTS / "fault_transfer/angle-study/tables/04_rank_events.csv")
    keys = ["local_index", "target"]
    signals = signals.loc[signals.test_fault == "LLL"].set_index(keys).sort_index()
    cohort = json.loads((REPORTS / "paper_noise/results/cohort_row9.json").read_text())
    noisy = signals.index.get_level_values("local_index").isin(cohort["indices"])
    runs = {
        "linear": ROOT / "training/20261129T160309Z/peer_linear_row9",
        "periodic": REPORTS / "paper_noise/training/20261127T055843Z/peergnn_gaussian_row9",
    }
    models = {"linear": "PeerGNN linear", "periodic": "PeerGNN no-depth + Gaussian"}
    records = []
    overlap = []
    for condition in ["clean", 40, 30, 20]:
        paired = signals.copy() if condition == "clean" else signals.loc[noisy].copy()
        expected = cohort["n_full"] if condition == "clean" else len(cohort["indices"])
        if len(paired) != expected or not paired.index.is_unique:
            raise ValueError("Physical signatures do not match cohort size")
        seed_hits = {}
        ranks = {}
        predictions = {}
        for name, run in runs.items():
            hits = []
            model_ranks = []
            model_predictions = []
            for seed in (42, 123, 456):
                if condition == "clean":
                    events = pd.read_csv(run / f"seed_{seed}/tables/per_scenario.csv")
                    hit = events.set_index(keys).top1.sort_index()
                    rank_col, pred_col = "rank_true", "pred"
                else:
                    path = ROOT / f"events/row9_{models[name]}_{seed}.csv"
                    if not path.exists():
                        break
                    events = pd.read_csv(path).rename(columns={"scenario": "local_index"})
                    events = events[(events.db == condition) & (events.draw == 2026)]
                    hit = events.assign(hit=events.predicted == events.target).set_index(keys).hit.sort_index()
                    rank_col, pred_col = "rank", "predicted"
                if not hit.index.equals(paired.index) or hit.isna().any():
                    raise ValueError("Event keys or outcomes differ between arms")
                hits.append(hit)
                indexed = events.set_index(keys).sort_index()
                model_ranks.append(indexed[rank_col])
                model_predictions.append(indexed[pred_col])
            if len(hits) == 3:
                seed_hits[name] = pd.concat(hits, axis=1, keys=[42,123,456]).astype(bool)
                paired[name] = seed_hits[name].mean(axis=1)
                ranks[name] = pd.concat(model_ranks, axis=1, keys=[42,123,456])
                predictions[name] = pd.concat(model_predictions, axis=1, keys=[42,123,456])
        if not set(runs).issubset(paired):
            continue
        paired["delta"] = paired.periodic - paired.linear
        lin, per = seed_hits["linear"], seed_hits["periodic"]
        either_top5 = (ranks["linear"] <= 5) | (ranks["periodic"] <= 5)
        for label, mask in {"both_correct": lin & per, "linear_only": lin & ~per,
                            "periodic_only": ~lin & per, "both_wrong": ~lin & ~per}.items():
            for seed in mask:
                selected = mask[seed]
                overlap.append(dict(condition=condition, outcome=label, seed=seed,
                                    events=int(selected.sum()), total=len(selected),
                                    same_prediction=int((selected & predictions["linear"][seed].eq(
                                        predictions["periodic"][seed])).sum()),
                                    target_in_either_top5=int((selected & either_top5[seed]).sum())))
        for (sag, rise), group in paired.groupby([paired.voltage_sag > 99, paired.current_rise > 99]):
            records.append(dict(condition=condition, sag_above_p99=sag, rise_above_p99=rise,
                                linear=group.linear.mean(), periodic=group.periodic.mean(),
                                **summarize(group.reset_index())))
    pd.DataFrame(records).to_csv(ROOT / "row9_gaussian_signal_gaps.csv", index=False)
    pd.DataFrame(overlap).to_csv(ROOT / "row9_gaussian_error_overlap.csv", index=False)


if __name__ == "__main__":
    main()
