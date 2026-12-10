import pandas as pd
import pytest

from eval.peer_fault_features_report import METRICS, paired_changes, select


def test_all_events_bootstrap_preserves_event_weights_within_locations():
    rows = []
    for seed in (42, 123, 456):
        for target, count in ((10, 1), (20, 3)):
            for arm in ("baseline", "mean"):
                hit = int(arm == "mean" and target == 20)
                rows.append(dict(train_fault="LL", test_fault="LLG", feeder="EPRIckt24", noise_db="clean",
                                 scope="all_events", target=target, seed=seed, arm=arm, n_events=count,
                                 **dict.fromkeys(METRICS, hit)))
    results = paired_changes(pd.DataFrame(rows))
    row, = select(results, {"arm": "mean", "metric": "top1"}).itertuples()
    assert row.delta == pytest.approx(0.75)
    assert row.ci95_low == 0.0
    assert row.ci95_high == 1.0
    assert row.locations == 2
