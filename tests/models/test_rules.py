"""Rule baselines: a planted fault is found, ties never favour low node ids, the label is never read, order is irrelevant."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from models.baselines import rules as R


def _scenario(n_nodes: int, fault_node: int, *, drop: float = 0.4, batch: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Healthy readings everywhere, a voltage drop and a current rise at ``fault_node``. Node 0 is the source."""

    x = np.zeros((batch, n_nodes, 9), dtype=np.float64)
    x[..., 0:4] = [0.30, 0.50, 0.90, 0.50]  # fault-time readings
    x[..., 4:8] = [0.30, 0.50, 0.90, 0.50]  # pre-fault readings (identical: no change)
    types = np.ones(n_nodes, dtype=np.int64)
    types[0] = R.SOURCE_TYPE
    x[..., 8] = types
    x[:, fault_node, 2] -= drop
    x[:, fault_node, 0] += 0.2
    x[:, fault_node, 3] += 0.1
    return x, types


@pytest.mark.parametrize("rule", R.SIGNAL_RULES)
def test_planted_fault_is_ranked_first(rule: str) -> None:
    if rule in {"abs:dI_ang", "z:dI_ang"}:
        pytest.skip("angle of current does not change in this toy scenario")
    x, types = _scenario(12, fault_node=7)
    scores = R.all_rule_scores(x, types, names=(rule,))[rule]
    ranked = R.rank_ready(scores, np.random.default_rng(0))
    assert int(np.argmax(ranked[0])) == 7


def test_ties_do_not_favour_low_node_ids() -> None:
    x, types = _scenario(10, fault_node=3, drop=0.0)
    x[:, 3, 0] -= 0.2  # undo the current rise: every node is identical, every rule is a pure tie
    x[:, 3, 3] -= 0.1
    x = np.repeat(x, 400, axis=0)
    scores = R.all_rule_scores(x, types, names=("abs:dV_mag",))["abs:dV_mag"]
    ranked = R.rank_ready(scores, np.random.default_rng(1))
    picks = np.argmax(ranked, axis=1)
    assert (picks == 0).mean() < 0.3  # chance is 0.1; an index bias would put it near 1.0
    assert len(np.unique(picks)) == 10


def test_scorer_never_reads_the_label() -> None:
    x, _ = _scenario(12, fault_node=5)
    graph_a = SimpleNamespace(x=x[0], edge_index=np.zeros((2, 0), dtype=np.int64), y=0)
    graph_b = SimpleNamespace(x=x[0], edge_index=np.zeros((2, 0), dtype=np.int64), y=9)
    out_a = R.RuleScorer("z:v_sag", seed=3).score(graph_a)
    out_b = R.RuleScorer("z:v_sag", seed=3).score(graph_b)
    np.testing.assert_array_equal(out_a, out_b)


def test_node_order_is_irrelevant() -> None:
    rng = np.random.default_rng(0)
    x, types = _scenario(15, fault_node=9)
    x[..., 1:, 0:8] += rng.normal(0.0, 0.01, size=x[..., 1:, 0:8].shape)
    order = rng.permutation(15)
    for rule in ("abs:dV_mag", "z:v_sag", "zc:all"):
        base = R.all_rule_scores(x, types, names=(rule,))[rule]
        shuffled = R.all_rule_scores(x[:, order], types[order], names=(rule,))[rule]
        np.testing.assert_allclose(shuffled, base[:, order], atol=1e-9)


def _path_context(n_nodes: int, types: np.ndarray) -> R.FeederContext:
    index = np.arange(n_nodes)
    hops = np.abs(index[:, None] - index[None, :]).astype(np.int32)
    return R.FeederContext.from_hops(hops, types)


def test_structure_rules_use_depth_and_centre() -> None:
    n_nodes = 40
    x, types = _scenario(n_nodes, fault_node=20, drop=0.4)
    x[:, 24, 2] -= 0.4  # a second, equally deviating node farther from the source
    x[:, 24, 0] += 0.2
    x[:, 24, 3] += 0.1
    context = _path_context(n_nodes, types)
    scores = R.all_rule_scores(x, types, context, names=("upstream_q5", "jordan_q5"))
    ranked_up = R.rank_ready(scores["upstream_q5"], np.random.default_rng(0))
    ranked_jc = R.rank_ready(scores["jordan_q5"], np.random.default_rng(0))
    assert int(np.argmax(ranked_up[0])) == 20  # the group {20, 24}: the one closer to the source
    assert int(np.argmax(ranked_jc[0])) == 22  # the middle of the group, a node that is not itself deviating


def test_structure_rule_without_topology_is_rejected() -> None:
    x, types = _scenario(10, fault_node=4)
    with pytest.raises(ValueError):
        R.all_rule_scores(x, types, None, names=("jordan_q1",))


def test_unknown_rule_is_rejected() -> None:
    with pytest.raises(KeyError):
        R.RuleScorer("not_a_rule")


def test_exploratory_smallest_rule_picks_the_node_that_changes_least() -> None:
    x, types = _scenario(12, fault_node=7)
    x[:, 1:, 2] -= 0.2  # every non-source node sags, except the planted node which is restored to its pre-fault value
    x[:, 7, 2] = x[:, 7, 6]
    scores = R.all_rule_scores(x, types, names=("smallest:dV_mag",))["smallest:dV_mag"]
    ranked = R.rank_ready(scores, np.random.default_rng(0))
    assert int(np.argmax(ranked[0])) in {0, 7}  # the source (never changed) or the planted node: both change least
    assert R.rule_family("smallest:dV_mag") == "exploratory"
