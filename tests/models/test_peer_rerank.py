"""PeerRerank: tree relations, start equal to ContrastGnn, batch independence, node-permutation equivariance, no labels."""

from __future__ import annotations

import inspect
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch

from models.proposed.peer_rerank import (
    N_PAIR,
    PeerRerank,
    lifting_table,
    pair_features,
    parent_array,
    tree_lca,
)

# 0 is the source; a deeper, uneven tree so the lifting table needs several levels.
PARENTS = [-1, 0, 0, 1, 1, 2, 3, 6, 7, 8, 4, 5]
TYPES = [4, 0, 0, 2, 5, 0, 0, 2, 0, 2, 2, 2]


def _edges(parents: list[int]) -> torch.Tensor:
    pairs = [(p, c) for c, p in enumerate(parents) if p >= 0]
    src = [p for p, c in pairs] + [c for p, c in pairs]
    dst = [c for p, c in pairs] + [p for p, c in pairs]
    return torch.tensor([src, dst], dtype=torch.long)


def _features(batch: int = 3, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(batch, len(TYPES), 9, generator=gen)
    x[..., 8] = torch.tensor(TYPES, dtype=torch.float32)
    return x


def _model(perturb: bool = True, **kwargs) -> PeerRerank:
    torch.manual_seed(0)
    model = PeerRerank(candidates=kwargs.pop("candidates", 5), **kwargs).eval()
    if perturb:  # the residual head starts at zero; give it weights so the reranker actually acts
        with torch.no_grad():
            model.head.weight.normal_(0.0, 0.5)
            model.head.bias.fill_(0.1)
    return model


def _bfs_hops(parents: list[int]) -> np.ndarray:
    n = len(parents)
    adj: list[list[int]] = [[] for _ in range(n)]
    for c, p in enumerate(parents):
        if p >= 0:
            adj[p].append(c)
            adj[c].append(p)
    out = np.zeros((n, n), dtype=np.int64)
    for s in range(n):
        seen, queue = {s: 0}, deque([s])
        while queue:
            a = queue.popleft()
            for b in adj[a]:
                if b not in seen:
                    seen[b] = seen[a] + 1
                    queue.append(b)
        out[s] = [seen[i] for i in range(n)]
    return out


def test_tree_lca_and_hops_match_brute_force() -> None:
    edges = _edges(PARENTS).numpy()
    parent, depth = parent_array(edges, len(PARENTS), 0)
    assert parent.tolist() == [0] + PARENTS[1:]
    up = lifting_table(torch.as_tensor(parent), int(depth.max()))
    depth_t = torch.as_tensor(depth)
    n = len(PARENTS)
    u = torch.arange(n).repeat_interleave(n)
    v = torch.arange(n).repeat(n)
    lca = tree_lca(up, depth_t, u, v)
    hops = (depth_t[u] + depth_t[v] - 2 * depth_t[lca]).view(n, n).numpy()
    assert np.array_equal(hops, _bfs_hops(PARENTS))
    # ancestors: lca(9, 8) = 8, lca(9, 10) = 1, lca(11, 9) = 0
    assert tree_lca(up, depth_t, torch.tensor([9, 9, 11]), torch.tensor([8, 10, 9])).tolist() == [8, 1, 0]


def test_pair_features_shape_and_antisymmetry() -> None:
    edges = _edges(PARENTS).numpy()
    parent, depth = parent_array(edges, len(PARENTS), 0)
    up = lifting_table(torch.as_tensor(parent), int(depth.max()))
    cand = torch.tensor([[9, 8, 1, 11]])
    s1 = torch.randn(1, 4)
    rank = torch.rand(1, 4, 8)
    pair = pair_features(cand, s1, rank, up, torch.as_tensor(depth), float(depth.max()))
    assert pair.shape == (1, 4, 4, N_PAIR)
    assert torch.allclose(pair[..., 0], pair[..., 0].transpose(1, 2))  # hop distance is symmetric
    assert torch.allclose(pair[..., 4:], -pair[..., 4:].transpose(1, 2))  # differences flip sign
    assert torch.equal(pair[..., 2], pair[..., 3].transpose(1, 2))  # "i above j" is "j below i"
    assert pair[0, 1, 0, 2] == 1.0 and pair[0, 0, 1, 3] == 1.0  # 8 is an ancestor of 9


def test_output_shapes() -> None:
    model, x, edges = _model(), _features(), _edges(PARENTS)
    assert model.encode(x, edges).shape == (3, len(TYPES))
    assert model.encode(x[0], edges).shape == (len(TYPES),)


def test_untrained_reranker_equals_contrast_gnn() -> None:
    model, x, edges = _model(perturb=False), _features(), _edges(PARENTS)
    assert torch.allclose(model.encode(x, edges), model.stage1.encode(x, edges), atol=1e-6)


def test_only_candidates_move_and_candidates_ignore_targets() -> None:
    model, x, edges = _model(candidates=4), _features(), _edges(PARENTS)
    _, s1, cand = model.shortlist(x, edges)
    assert torch.equal(cand, torch.topk(model.stage1.encode(x, edges), 4, dim=1).indices)
    final = model.encode(x, edges)
    moved = ~torch.isclose(final, s1, atol=1e-7)
    in_cand = torch.zeros_like(moved).scatter(1, cand, True)
    assert not (moved & ~in_cand).any()
    assert moved.any()
    assert "target" not in " ".join(inspect.signature(model.encode).parameters)


def test_true_node_outside_shortlist_is_not_inserted_and_still_gets_gradient() -> None:
    # eval mode keeps dropout off so both shortlists are deterministic; gradients still flow
    model, x, edges = _model(candidates=3), _features(batch=1), _edges(PARENTS)
    with torch.no_grad():
        _, s1, cand = model.shortlist(x, edges)
    outside = [i for i in range(len(TYPES)) if i not in cand[0].tolist()][0]
    targets = torch.tensor([outside])
    total, ce = model.training_loss(x, edges, targets, "IEEE34", torch.nn.CrossEntropyLoss())
    with torch.no_grad():
        _, _, cand_after = model.shortlist(x, edges)
    assert torch.equal(cand, cand_after)
    assert outside not in cand_after[0].tolist()
    total.backward()
    assert model.stage1.readout[-1].weight.grad.abs().sum() > 0


def test_scenarios_in_a_batch_are_independent() -> None:
    model, x, edges = _model(), _features(), _edges(PARENTS)
    together = model.encode(x, edges)
    for i in range(x.shape[0]):
        assert torch.allclose(together[i], model.encode(x[i : i + 1], edges)[0], atol=1e-5)


def test_node_permutation_equivariance() -> None:
    model, x, edges = _model(), _features(), _edges(PARENTS)
    perm = torch.tensor([3, 0, 6, 1, 5, 2, 4, 11, 9, 7, 10, 8])
    inverse = torch.argsort(perm)
    out = model.encode(x, edges)
    out_perm = model.encode(x[:, perm], inverse[edges])
    assert torch.allclose(out_perm, out[:, perm], atol=1e-5)


def test_reranker_uses_the_tree() -> None:
    model, x = _model(graph_layers=0, use_depth=False), _features()
    path = list(range(-1, len(TYPES) - 1))  # same nodes, a path instead of the tree
    a = model.encode(x, _edges(PARENTS))
    b = model.encode(x, _edges(path))
    assert torch.allclose(model.stage1.encode(x, _edges(PARENTS)), model.stage1.encode(x, _edges(path)))
    assert not torch.allclose(a, b, atol=1e-5)


def test_every_parameter_receives_a_gradient() -> None:
    model = _model().train()
    total, _ = model.training_loss(_features(), _edges(PARENTS), torch.tensor([0, 3, 9]), "IEEE34",
                                   torch.nn.CrossEntropyLoss())
    total.backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_training_loss_adds_the_shortlist_term() -> None:
    x, edges, targets = _features(), _edges(PARENTS), torch.tensor([0, 3, 9])
    criterion = torch.nn.CrossEntropyLoss()
    plain = _model(shortlist_weight=0.0)
    total, ce = plain.training_loss(x, edges, targets, "IEEE34", criterion)
    assert torch.allclose(total, ce)
    assert torch.allclose(ce, criterion(plain.encode(x, edges), targets))
    weighted = _model(shortlist_weight=0.5)
    total, ce = weighted.training_loss(x, edges, targets, "IEEE34", criterion)
    assert torch.allclose(total, ce + 0.5 * criterion(weighted.stage1.encode(x, edges), targets))


def test_finite_on_degenerate_inputs_and_tiny_graphs() -> None:
    x = torch.zeros(2, len(TYPES), 9)
    x[..., 8] = torch.tensor(TYPES, dtype=torch.float32)
    assert torch.isfinite(_model().encode(x, _edges(PARENTS))).all()
    small = _features()[:, :3]
    assert _model(candidates=16).encode(small, _edges([-1, 0, 0])).shape == (3, 3)  # K capped at N


def test_rejects_bad_configuration() -> None:
    with pytest.raises(ValueError):
        PeerRerank(candidates=1)
    with pytest.raises(ValueError):
        PeerRerank(rerank_layers=0)
    with pytest.raises(ValueError):
        PeerRerank(shortlist_weight=-1.0)


def test_factory_builds_from_experiment_spec() -> None:
    from models.baselines.factory import build_scorer
    from training.experiment import experiment_from_mapping

    spec = experiment_from_mapping(
        {"model_id": "peer_rerank", "split": "size_transfer", "train": False, "hidden_dim": 64, "candidates": 8,
         "rerank_layers": 1, "shortlist_weight": 0.5, "graph_layers": 0, "use_depth": False, "scale_augment": 0.5},
        source_path=Path("peer_rerank.yaml"),
    )
    model = build_scorer(spec, seed=0, overrides={"graph_layers": 1})
    assert isinstance(model, PeerRerank)
    assert model.candidates == 8 and model.rerank_layers == 1 and model.shortlist_weight == 0.5
    assert model.graph_layers == 1 and model.scale_augment == 0.5 and not model.stage1.use_depth
