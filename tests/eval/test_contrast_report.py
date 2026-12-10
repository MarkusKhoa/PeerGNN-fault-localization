"""Tests for the pure helpers in eval.contrast_report."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eval.contrast_report import (
    METRICS,
    ROWS,
    accuracy_by_type,
    aggregate_rows,
    hop_cdf,
    location_consistency,
    paper_reference,
    same_type_error_share,
    wrong_answer_hops,
)


def _per_scenario() -> pd.DataFrame:
    # Two seeds, three scenarios each. Location 0 always right, location 1 always wrong, location 2 mixed.
    rows = []
    for seed in (1, 2):
        rows += [
            {"seed": seed, "target": 0, "top1": 1, "true_type": 2, "pred_type": 2, "hop_error": 0},
            {"seed": seed, "target": 1, "top1": 0, "true_type": 0, "pred_type": 5, "hop_error": 3},
            {"seed": seed, "target": 2, "top1": int(seed == 1), "true_type": 2, "pred_type": 2, "hop_error": 0 if seed == 1 else 1},
        ]
    return pd.DataFrame(rows)


def test_paper_reference_covers_every_row_and_metric() -> None:
    table = paper_reference()
    assert set(table["row"]) == set(ROWS)
    assert set(table["metric"]) == set(METRICS)
    top1_row3 = table[(table["row"] == 3) & (table["metric"] == "top1")].iloc[0]
    assert np.isclose(top1_row3["mean"], 0.4402)
    wbe_row2 = table[(table["row"] == 2) & (table["metric"] == "wbe_norm")].iloc[0]
    assert np.isclose(wbe_row2["mean"], 0.40)  # not scaled: only accuracy and F1 are percentages


def test_aggregate_rows_uses_sample_std() -> None:
    seeds = pd.DataFrame({"row": [4, 4, 4], "seed": [1, 2, 3], **{m: [0.2, 0.4, 0.6] for m in METRICS}})
    out = aggregate_rows(seeds).iloc[0]
    assert np.isclose(out["top1_mean"], 0.4)
    assert np.isclose(out["top1_std"], 0.2)
    assert out["n_seeds"] == 3


def test_location_consistency_counts() -> None:
    info = location_consistency(_per_scenario())
    assert info == {"n_locations": 3, "always_right": 1, "never_right": 1, "mixed": 1}


def test_accuracy_by_type_counts_per_seed() -> None:
    table = accuracy_by_type(_per_scenario()).set_index("true_type")
    assert table.loc[2, "n"] == 2 and table.loc[0, "n"] == 1
    assert np.isclose(table.loc[0, "top1"], 0.0)
    assert np.isclose(table.loc[2, "top1"], 0.75)


def test_same_type_error_share() -> None:
    # Wrong rows: location 1 in both seeds (types differ) and location 2 in seed 2 (types equal): 1 of 3.
    assert np.isclose(same_type_error_share(_per_scenario()), 1 / 3)
    assert np.isnan(same_type_error_share(_per_scenario().assign(top1=1)))


def test_wrong_answer_hops() -> None:
    # Wrong rows: location 1 twice (3 hops each) and location 2 in seed 2 (1 hop): 3 of 6 scenarios.
    out = wrong_answer_hops(_per_scenario())
    assert np.isclose(out["wrong_share"], 0.5)
    assert np.isclose(out["wrong_within_2_hops"], 1 / 3)
    assert np.isclose(out["wrong_median_hops"], 3.0)
    assert np.isnan(wrong_answer_hops(_per_scenario().assign(top1=1))["wrong_median_hops"])


def test_hop_cdf_is_monotone_and_ends_at_one() -> None:
    frames = hop_cdf(_per_scenario(), max_hop=4)
    assert len(frames) == 2
    for frame in frames:
        shares = frame["share"].to_numpy()
        assert np.all(np.diff(shares) >= 0)
        assert np.isclose(shares[-1], 1.0)


def _controls() -> pd.DataFrame:
    rows = []
    for row, shuffled in ((3, [0.03, 0.04, 0.045]), (2, [0.016, 0.06, 0.068])):
        rows += [{"row": row, "condition": "Full model", "seed": s, "top1": 0.9} for s in (1, 2, 3)]
        rows += [{"row": row, "condition": "Structure only", "seed": s, "top1": 0.02} for s in (1, 2, 3)]
        rows += [{"row": row, "condition": "Label-shuffled", "seed": s, "top1": v} for s, v in zip((1, 2, 3), shuffled)]
    return pd.DataFrame(rows)


def test_control_summary_counts_seeds_above_the_limit_only_for_shuffled_labels() -> None:
    from eval.contrast_report import control_summary

    out = control_summary(_controls()).set_index(["row", "condition"])
    assert out.loc[(3, "Label-shuffled"), "seeds_above_limit"] == 0
    assert out.loc[(2, "Label-shuffled"), "seeds_above_limit"] == 2
    assert out.loc[(2, "Full model"), "seeds_above_limit"] == -1
    assert out.loc[(2, "Label-shuffled"), "max"] == 0.068


def test_criteria_markdown_reports_each_verdict_from_the_numbers() -> None:
    from eval.contrast_report import control_summary, criteria_markdown

    gaps = {"a": {"relative_gap": 1e-6, "same_argmax": 1.0}}
    fresh = {
        "guards": {"permutation_gap": gaps, "exact_duplicates_with_training_feeders": {"fresh_ckt7": 0}},
        "splits": {"fresh_ckt7": {"uniform": 0.001}, "fresh_ieee37": {"uniform": 0.025}},
        "summary": {
            "contrastgnn_row3/fresh_ckt7": {"top1": {"mean": 0.6}, "top1_pooled_ci95": [0.5, 0.7]},
            "contrastgnn_row3/fresh_ieee37": {"top1": {"mean": 0.026}, "top1_pooled_ci95": [0.0, 0.08]},
        },
    }
    text = criteria_markdown(control_summary(_controls()), fresh)
    lines = {line.split("|")[1].strip(): line for line in text.splitlines()[2:]}
    assert "limit exceeded" in lines["C1 label shuffle"]
    assert lines["C3 node-order invariance"].rstrip().endswith("pass |")
    assert lines["C4 exact duplicates"].rstrip().endswith("pass |")
    assert lines["C5 EPRIckt7"].rstrip().endswith("pass |")
    assert lines["C5 IEEE37"].rstrip().endswith("fail |")


def test_control_and_clean_feeder_figures_build() -> None:
    from matplotlib.figure import Figure

    from eval.contrast_report import plot_controls, plot_fresh_feeders

    assert isinstance(plot_controls(_controls(), 0.0224), Figure)
    summary = {f"{m}_{t}/fresh_ckt7": {"top1": {"mean": 0.5}, "top1_per_seed": [0.4, 0.6]} for m in ("contrastgnn", "ggnn") for t in ("row3", "row2")}
    assert isinstance(plot_fresh_feeders(summary, {"fresh_ckt7": 0.0008}), Figure)
