"""Tests for the type-conditioned sweep network (models/proposed/sweep_gnn.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from models.proposed.sweep_gnn import SOURCE_TYPE, TYPE_CHANNEL, SweepGnn, build_rooted_tree

DATA_ROOT = Path(__file__).resolve().parents[2] / "Datasets" / "Datasets"


def _symmetric(edges: list[tuple[int, int]]) -> torch.Tensor:
    return torch.tensor(edges + [(b, a) for a, b in edges], dtype=torch.long).T


def _random_tree(n_nodes: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return _symmetric([(int(rng.integers(0, i)), i) for i in range(1, n_nodes)])


def _features(n_nodes: int, batch: int = 3, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(batch, n_nodes, 9, generator=gen)
    types = torch.randint(0, 11, (n_nodes,), generator=gen).float()
    types[types == SOURCE_TYPE] = SOURCE_TYPE + 1  # real feeders have at most one source node
    types[0] = SOURCE_TYPE
    x[..., TYPE_CHANNEL] = types
    return x


def test_rooted_tree_levels_and_parents_on_a_small_tree() -> None:
    #      0
    #     / \
    #    1   2
    #   / \
    #  3   4
    edges = _symmetric([(0, 1), (0, 2), (1, 3), (1, 4)]).numpy()
    tree = build_rooted_tree(edges, 5, root=0)
    assert [lvl.tolist() for lvl in tree.levels] == [[0], [1, 2], [3, 4]]
    assert tree.depth.tolist() == [0, 1, 1, 2, 2]
    assert tree.parent_local[1].tolist() == [0, 0]
    assert tree.parent_local[2].tolist() == [0, 0]  # both children of node 1, which sits at position 0 of level 1
    assert tree.has_child[1].tolist() == [True, False]
    assert tree.inverse[tree.order].tolist() == list(range(5))


def test_graph_with_a_cycle_is_rejected() -> None:
    edges = _symmetric([(0, 1), (1, 2), (2, 0)]).numpy()
    with pytest.raises(ValueError, match="not a tree"):
        build_rooted_tree(edges, 3, root=0)


def test_disconnected_graph_is_rejected() -> None:
    edges = _symmetric([(0, 1), (2, 3)]).numpy()
    with pytest.raises(ValueError, match="not"):
        build_rooted_tree(edges, 4, root=0)


def test_shapes_for_single_and_batched_features() -> None:
    model = SweepGnn()
    edge_index = _random_tree(30)
    x = _features(30)
    assert tuple(model.encode(x, edge_index).shape) == (3, 30)
    assert tuple(model.encode(x[0], edge_index).shape) == (30,)


def test_batched_logits_match_each_graph_alone() -> None:
    model = SweepGnn().eval()
    edge_index = _random_tree(40, seed=1)
    x = _features(40, batch=4, seed=1)
    with torch.no_grad():
        batched = model.encode(x, edge_index)
        alone = torch.stack([model.encode(x[i], edge_index) for i in range(4)])
    assert torch.allclose(batched, alone, atol=1e-5)


def test_parameter_count_is_close_to_the_ggnn_budget() -> None:
    count = sum(p.numel() for p in SweepGnn().parameters())
    assert 8_000 <= count <= 13_000


def test_parameter_count_does_not_depend_on_the_graph() -> None:
    model = SweepGnn()
    before = sum(p.numel() for p in model.parameters())
    model.encode(_features(20), _random_tree(20))
    model.encode(_features(150), _random_tree(150))
    assert sum(p.numel() for p in model.parameters()) == before


def test_gradients_reach_type_embedding_and_both_sweeps_after_a_step() -> None:
    torch.manual_seed(0)
    model = SweepGnn()
    edge_index = _random_tree(50, seed=2)
    x = _features(50, batch=2, seed=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(2):  # the low-rank U starts at zero, so V only gets a gradient after one update
        optimizer.zero_grad()
        model.encode(x, edge_index).logsumexp(dim=-1).sum().backward()
        optimizer.step()
    optimizer.zero_grad()
    model.encode(x, edge_index).logsumexp(dim=-1).sum().backward()
    for name in ("type_emb.weight", "up_message.weight", "up_cell.weight_ih", "up_u", "up_v",
                 "root_proj.weight", "down_cell.weight_ih", "down_u", "down_v", "readout_hidden.weight"):
        param = dict(model.named_parameters())[name]
        assert param.grad is not None and float(param.grad.abs().sum()) > 0.0, name


def test_relabelling_the_nodes_permutes_the_scores() -> None:
    torch.manual_seed(0)
    n = 35
    model = SweepGnn().eval()
    edge_index = _random_tree(n, seed=3)
    x = _features(n, batch=2, seed=3)
    perm = torch.randperm(n)  # new index of old node i is perm[i]
    perm_edges = perm[edge_index]
    x_perm = torch.empty_like(x)
    x_perm[:, perm] = x
    with torch.no_grad():
        original = model.encode(x, edge_index)
        relabelled = model.encode(x_perm, perm_edges)
    assert torch.allclose(relabelled[:, perm], original, atol=1e-5)


def test_unknown_type_codes_are_clamped_instead_of_crashing() -> None:
    model = SweepGnn()
    edge_index = _random_tree(12)
    x = _features(12)
    x[:, 5, TYPE_CHANNEL] = 99.0
    assert torch.isfinite(model.encode(x, edge_index)).all()


def test_deep_path_of_177_levels_runs_forward_and_backward() -> None:
    n = 178
    edge_index = _symmetric([(i, i + 1) for i in range(n - 1)])
    x = _features(n, batch=2)
    out = SweepGnn().encode(x, edge_index)
    out.logsumexp(dim=-1).sum().backward()
    assert out.shape == (2, n) and torch.isfinite(out).all()


@pytest.mark.parametrize(
    "switches",
    [
        {},
        {"typed": False},
        {"pool": "mean"},
        {"sweeps": "up"},
        {"sweeps": "down"},
        {"shuffle_types": True},
        {"typed": False, "pool": "mean"},
    ],
)
def test_every_ablation_switch_builds_and_runs(switches: dict) -> None:
    model = SweepGnn(**switches)
    out = model.encode(_features(25), _random_tree(25, seed=4))
    assert out.shape == (3, 25) and torch.isfinite(out).all()


def test_untyped_control_has_no_embedding_and_fewer_parameters() -> None:
    typed, untyped = SweepGnn(), SweepGnn(typed=False)
    assert untyped.type_emb is None
    assert sum(p.numel() for p in untyped.parameters()) < sum(p.numel() for p in typed.parameters())


def test_shuffled_types_change_the_output() -> None:
    torch.manual_seed(0)
    edge_index = _random_tree(40, seed=5)
    x = _features(40, batch=1, seed=5)
    plain = SweepGnn(shuffle_types=False)
    shuffled = SweepGnn(shuffle_types=True)
    shuffled.load_state_dict(plain.state_dict())
    with torch.no_grad():
        assert not torch.allclose(plain.encode(x, edge_index), shuffled.encode(x, edge_index))


def test_invalid_options_are_rejected() -> None:
    with pytest.raises(ValueError):
        SweepGnn(pool="sum")
    with pytest.raises(ValueError):
        SweepGnn(sweeps="sideways")
    with pytest.raises(ValueError):
        SweepGnn(in_channels=8)


def test_subtree_sizes_on_a_small_tree() -> None:
    edges = _symmetric([(0, 1), (0, 2), (1, 3), (1, 4)]).numpy()
    tree = build_rooted_tree(edges, 5, root=0)
    assert [s.tolist() for s in tree.subtree_size] == [[5], [3, 1], [1, 1]]


def test_default_model_is_unchanged_by_the_direct_switch() -> None:
    plain = SweepGnn()
    assert sum(p.numel() for p in plain.parameters()) == 11_061
    assert not any(name.endswith("_proj") and name.startswith(("peak", "mean", "path")) for name, _ in plain.named_parameters())
    # direct=False draws the same random numbers as the model trained before the switch existed
    torch.manual_seed(7)
    a = SweepGnn()
    torch.manual_seed(7)
    b = SweepGnn(direct=False)
    for (name, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), name


def test_direct_model_is_larger_but_stays_in_the_budget() -> None:
    plain, direct = SweepGnn(), SweepGnn(direct=True)
    extra = sum(p.numel() for p in direct.parameters()) - sum(p.numel() for p in plain.parameters())
    assert 0 < extra < 3_000
    assert 8_000 <= sum(p.numel() for p in direct.parameters()) <= 14_000


def test_direct_channels_match_a_hand_computation_on_a_small_tree() -> None:
    #      0
    #     / \
    #    1   2
    #   / \
    #  3   4
    edges = _symmetric([(0, 1), (0, 2), (1, 3), (1, 4)])
    model = SweepGnn(direct=True, direct_dim=3).eval()
    x = _features(5, batch=2, seed=9)
    parent = {1: 0, 2: 0, 3: 1, 4: 1}
    with torch.no_grad():
        tree = model._tree_for(x, edges)
        view = tree.on(x.device)
        node_type = x[0, :, TYPE_CHANNEL].round().long().clamp(0, 10)
        h0 = torch.relu(model.input_proj(x[..., :TYPE_CHANNEL]) + model.type_emb(node_type).unsqueeze(0))
        h0_levels = [h0[:, nodes] for nodes in view["levels"]]
        peak, mean, path = model._direct_channels(h0_levels, tree, view)
        p_src, m_src, q_src = model.peak_proj(h0), model.mean_proj(h0), model.path_proj(h0)
    children = {0: [1, 2], 1: [3, 4], 2: [], 3: [], 4: []}

    def subtree(node: int) -> list[int]:
        return [node] + [n for c in children[node] for n in subtree(c)]

    for node in range(5):
        members = subtree(node)
        assert torch.allclose(peak[:, node], p_src[:, members].amax(dim=1), atol=1e-5), node
        assert torch.allclose(mean[:, node], m_src[:, members].mean(dim=1), atol=1e-5), node
        walk, cur = [node], node
        while cur in parent:
            cur = parent[cur]
            walk.append(cur)
        assert torch.allclose(path[:, node], q_src[:, walk].mean(dim=1), atol=1e-5), node


def test_direct_batch_matches_single_and_relabelling_permutes() -> None:
    torch.manual_seed(0)
    n = 33
    model = SweepGnn(direct=True).eval()
    edge_index = _random_tree(n, seed=11)
    x = _features(n, batch=3, seed=11)
    perm = torch.randperm(n)
    x_perm = torch.empty_like(x)
    x_perm[:, perm] = x
    with torch.no_grad():
        batched = model.encode(x, edge_index)
        alone = torch.stack([model.encode(x[i], edge_index) for i in range(3)])
        relabelled = model.encode(x_perm, perm[edge_index])
    assert torch.allclose(batched, alone, atol=1e-5)
    assert torch.allclose(relabelled[:, perm], batched, atol=1e-5)


def test_direct_channels_pass_gradient_to_a_node_100_hops_away() -> None:
    """Hypothesis H3: the gated sweeps shrink the gradient with distance; the direct channels do not."""

    n = 178
    edge_index = _symmetric([(i, i + 1) for i in range(n - 1)])
    x = _features(n, batch=1, seed=3)
    far = 120  # 120 hops from node 0 along the path; take the score of node 20 (100 hops apart)

    def gradient_at_far_node(model: SweepGnn) -> float:
        feats = x.clone().requires_grad_(True)
        model.eval().encode(feats, edge_index)[0, 20].backward()
        return float(feats.grad[0, far, :TYPE_CHANNEL].abs().sum())

    torch.manual_seed(0)
    gated = gradient_at_far_node(SweepGnn(direct=False))
    torch.manual_seed(0)
    direct = gradient_at_far_node(SweepGnn(direct=True))
    assert direct > 0.0
    assert direct > 10.0 * gated or gated == 0.0


@pytest.mark.skipif(not DATA_ROOT.is_dir(), reason="Chen release not extracted")
def test_real_directed_epri_tree_has_the_source_as_root_and_matches_edge_direction() -> None:
    from data.graphs import as_undirected_binary, load_adjacency_matrix

    adjacency = load_adjacency_matrix(DATA_ROOT / "Adjacency_Matrices" / "EPRIckt5_adj.pt")
    directed = adjacency != 0
    assert not (directed == directed.T).all()  # EPRI adjacency is stored one way
    root = int(np.flatnonzero(directed.sum(axis=0) == 0)[0])  # the only node without an incoming edge
    undirected = as_undirected_binary(adjacency)
    sources, targets = np.nonzero(undirected)
    tree = build_rooted_tree(np.stack([sources, targets]), undirected.shape[0], root=root)
    assert root == 0
    parent_of = {}
    for src, dst in zip(*np.nonzero(directed)):
        parent_of[int(dst)] = int(src)
    for depth in range(1, tree.max_depth + 1):
        nodes = tree.levels[depth]
        parents = tree.levels[depth - 1][tree.parent_local[depth]]
        assert all(parent_of[int(n)] == int(p) for n, p in zip(nodes, parents))
