"""Smoke and correctness tests for eval/plots.py using tiny synthetic inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from eval import plots  # noqa: E402


def _runs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feeder": ["DISCOp21"] * 3 + ["EPRIckt24"] * 3,
            "method": ["B1 GGNN"] * 6,
            "seed": [1, 2, 3] * 2,
            "value": [0.4, 0.45, 0.35, 0.1, 0.5, 0.6],
        }
    )


def _refs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feeder": ["DISCOp21", "DISCOp21"],
            "method": ["B1 GGNN", "B0 random forest"],
            "value": [0.44, 0.68],
        }
    )


def test_bfs_hops_on_toy_feeder_matches_hand_count() -> None:
    _, edges, _ = plots.toy_feeder()
    hops = plots.bfs_hops(edges, 9, 12)
    assert hops[9] == 0
    assert hops[8] == 1
    assert hops[7] == 2  # the model's guess in the glossary figure is 2 hops from the fault
    assert (hops >= 0).all()


def test_message_passing_counts_are_monotone_and_reach_known_values() -> None:
    counts = plots.message_passing_counts(5, 9)
    assert counts == sorted(counts)
    assert counts[0] == 1
    assert counts[1] == 2  # node 9 has one neighbour (node 8)


def test_total_variation_bounds() -> None:
    assert plots.total_variation(np.array([1, 1]), np.array([2, 2])) == pytest.approx(0.0)
    assert plots.total_variation(np.array([1, 0]), np.array([0, 1])) == pytest.approx(1.0)


def test_structure_shift_scores_identical_feeder_is_zero() -> None:
    type_counts = {"A": {0: 5, 2: 5}, "B": {0: 5, 2: 5}}
    degree_counts = {"A": np.array([0, 4, 6]), "B": np.array([0, 4, 6])}
    out = plots.structure_shift_scores(type_counts, degree_counts, train=["A"], test=["B"])
    assert out.loc[0, "type_mix_shift"] == pytest.approx(0.0)
    assert out.loc[0, "degree_shift"] == pytest.approx(0.0)


def test_ordered_feeders_keeps_unknown_names() -> None:
    assert plots.ordered_feeders(["EPRIckt24", "IEEE34", "NewFeeder", "DISCOp21"]) == [
        "IEEE34",
        "DISCOp21",
        "EPRIckt24",
        "NewFeeder",
    ]


def test_non_bus_share() -> None:
    counts = pd.DataFrame({"node_type": [0, 2, 5], "n_scenarios": [20, 50, 30]})
    assert plots.non_bus_share(counts) == pytest.approx(80.0)


@pytest.mark.parametrize(
    "build",
    [
        lambda: plots.plot_glossary(),
        lambda: plots.plot_message_passing_steps(),
        lambda: plots.plot_metric_dots(_runs(), _refs(), ylabel="Top-1", title="t"),
        lambda: plots.plot_metric_dots(_runs(), _refs().iloc[0:0], ylabel="Top-1", title="t"),
        lambda: plots.plot_selected_depth(
            pd.DataFrame({"experiment": ["x"] * 3, "seed": [1, 2, 3], "T": [4, 16, 32], "top1": [0.4, 0.5, 0.3]})
        ),
        lambda: plots.plot_coverage(
            pd.DataFrame(
                {
                    "experiment": ["x"] * 8,
                    "seed": [1] * 4 + [2] * 4,
                    "radius": [1, 2, 3, 5] * 2,
                    "coverage": [0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5],
                }
            )
        ),
        lambda: plots.plot_label_types(
            pd.DataFrame(
                {"feeder": ["IEEE34", "IEEE34", "DISCOp21"], "node_type": [0, 2, 0], "n_scenarios": [3, 7, 5]}
            )
        ),
        lambda: plots.plot_split_sizes(
            pd.DataFrame(
                {
                    "split": ["s", "s"],
                    "role": ["train", "test"],
                    "feeder": ["IEEE34", "DISCOp21"],
                    "n_scenarios": [100, 20],
                }
            )
        ),
        lambda: plots.plot_ieee37_permutation(
            np.array([0, 2, 5, 2]),
            np.array([0, 5, 2, 2]),
            other_label="LL",
            duplicate_groups=3,
            duplicate_total=10,
            duplicate_label="dup",
        ),
        lambda: plots.plot_literature_map(
            [
                {"name": "A", "role": "r", "papers": [{"label": "p1", "year": 2020}, {"label": "p2", "year": None}]},
                {"name": "B", "role": "r2", "papers": [{"label": "p3", "year": 2021}]},
            ]
        ),
    ],
)
def test_every_plot_builds_and_renders(build, tmp_path) -> None:
    fig = build()
    out = tmp_path / "fig.png"
    fig.savefig(out, dpi=40)
    assert out.stat().st_size > 1000


def test_structure_shift_figure_renders(tmp_path) -> None:
    type_counts = {"A": {0: 5, 2: 5}, "B": {0: 2, 2: 8}}
    degree_counts = {"A": np.array([0, 4, 6]), "B": np.array([0, 6, 4])}
    shift = plots.structure_shift_scores(type_counts, degree_counts, train=["A"], test=["B"])
    fig = plots.plot_structure_shift(
        type_counts, degree_counts, {"A": 5, "B": 9}, train=["A"], test=["B"], shift=shift
    )
    fig.savefig(tmp_path / "s.png", dpi=40)
    assert (tmp_path / "s.png").exists()


def test_toy_depths_and_sweep_progress_match_the_hand_count() -> None:
    depth = plots.toy_depths()
    assert depth.max() == 5 and depth[0] == 0
    assert plots.sweep_progress(5, "up") == set(range(12))  # backward sweep finishes at the root
    assert plots.sweep_progress(5, "down") == set(range(12))  # forward sweep reaches every leaf
    assert plots.sweep_progress(1, "down") == {0, 1}
    assert plots.sweep_progress(1, "up") == {int(n) for n in np.flatnonzero(depth >= 4)}


def test_tree_layout_places_parents_by_depth_and_between_their_children() -> None:
    parent = np.array([-1, 0, 0, 1, 1])
    depth = np.array([0, 1, 1, 2, 2])
    xy = plots.tree_layout(parent, depth)
    assert xy[:, 0].tolist() == [0, 1, 1, 2, 2]
    assert xy[1, 1] == pytest.approx((xy[3, 1] + xy[4, 1]) / 2)
    assert len({tuple(row) for row in xy.tolist()}) == 5  # no two nodes on the same spot


def test_sweep_figures_render(tmp_path) -> None:
    plots.plot_sweep_vs_synchronous().savefig(tmp_path / "b.png", dpi=40)
    feeders = [
        {"name": "toy", "role": "test", "parent": np.array([-1, 0, 0, 1, 1]), "depth": np.array([0, 1, 1, 2, 2]),
         "types": np.array([4, 5, 2, 2, 0])}
    ]
    plots.plot_rooted_feeders(feeders).savefig(tmp_path / "c.png", dpi=40)
    for name in ("b.png", "c.png"):
        assert (tmp_path / name).stat().st_size > 1000


def test_evidence_figures_render(tmp_path) -> None:
    curve = pd.DataFrame({"hop": [0, 1, 2, 3], "mean_share_per_node": [0.3, 0.1, 0.01, 0.0]})
    plots.plot_sensitivity_profile({"DISCOp21": {"GGNN (B1)": [curve, curve], "SweepGnn": [curve]}}).savefig(
        tmp_path / "d.png", dpi=40
    )
    group = pd.DataFrame({"group": ["0 to 4", "5+"], "top1": [0.5, 0.3], "hop_error": [1.0, 4.0], "n": [10, 5]})
    plots.plot_accuracy_by_group(
        {"DISCOp21": {"GGNN (B1)": group, "SweepGnn": group}}, xlabel="depth", title="t"
    ).savefig(tmp_path / "e.png", dpi=40)
    table = pd.DataFrame(
        [{"type": t, "direction": d, "correction": 0.1, "ratio": 0.2 + 0.01 * t} for d in ("up", "down") for t in range(11)]
    )
    plots.plot_type_embeddings(np.random.default_rng(0).random((11, 6)), table, present=[0, 2, 4, 5, 10]).savefig(
        tmp_path / "f.png", dpi=40
    )
    scenarios = [{"true": 4, "preds": {"GGNN (B1)": 3, "SweepGnn": 4}, "note": "demo"}]
    plots.plot_scenario_pair(
        np.array([-1, 0, 0, 1, 1]), np.array([0, 1, 1, 2, 2]), np.array([4, 5, 2, 2, 0]), scenarios, "toy"
    ).savefig(tmp_path / "g.png", dpi=40)
    for name in ("d.png", "e.png", "f.png", "g.png"):
        assert (tmp_path / name).stat().st_size > 1000


def test_failure_analysis_figures_render(tmp_path) -> None:
    curve = pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [2.0, 1.2, 1.0], "val_loss": [2.1, 1.3, 1.1]})
    plots.plot_training_curves({"v1": [curve, curve], "v2": [curve, curve]}, {"v1": [0.4, 0.3], "v2": [0.5, 0.45]}, [42, 123]).savefig(
        tmp_path / "a.png", dpi=40
    )
    left = pd.DataFrame({"label": ["B1", "B1"], "seed": [42, 123], "x": [0.7, 0.8], "y": [0.4, 0.3]})
    right = pd.DataFrame({"label": ["v1", "v1"], "seed": [42, 123], "x": [0.8, 0.7], "y": [0.4, 0.2]})
    plots.plot_val_vs_test(left, right).savefig(tmp_path / "b.png", dpi=40)
    matrix = pd.DataFrame([[0.5, 0.5], [0.2, 0.8]], index=[0, 2], columns=[0, 2])
    plots.plot_type_confusion({"seed 42": matrix}, {"seed 42": pd.Series({0: 10, 2: 20})}).savefig(tmp_path / "c.png", dpi=40)
    cdf = pd.DataFrame({"hop": np.arange(21), "share": np.linspace(0.3, 1, 21)})
    plots.plot_hop_cdf({"DISCOp21": {"B1": [cdf, cdf], "v1": [cdf]}}).savefig(tmp_path / "d.png", dpi=40)
    table = pd.DataFrame(
        {"panel": ["DISCOp21"] * 2, "seed": [42, 123], "both": [5, 4], "only_a": [2, 3], "only_b": [2, 1], "neither": [1, 2],
         "n": [10, 10], "oracle_top1": [0.9, 0.8]}
    )
    plots.plot_paired_correctness(table, "GGNN (B1)", "SweepGnn").savefig(tmp_path / "e.png", dpi=40)
    contrast = pd.DataFrame(
        {"feeder": ["IEEE34", "DISCOp21"], "true": [0.2, 0.1], "hop1": [0.1, 0.05], "hop2to4": [0.02, 0.01], "hop5plus": [0.01, 0.01]}
    )
    plots.plot_signal_contrast(contrast, ["IEEE34"], ["DISCOp21"]).savefig(tmp_path / "f.png", dpi=40)
    for name in "abcdef":
        assert (tmp_path / f"{name}.png").stat().st_size > 1000
