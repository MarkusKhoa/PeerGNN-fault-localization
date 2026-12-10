"""Compare the batched tree operator with explicit edge removal on a branched feeder."""

import networkx as nx
import pytest
import torch

from models.proposed.contrast_gnn import scenario_rank
from models.proposed.edge_cut import EdgeCutScorer


def direct(model, x, edges):
    graph = nx.Graph()
    graph.add_nodes_from(range(x.size(1)))
    graph.add_edges_from(edges.T.tolist())
    pre, post = x[..., 4:8], x[..., :4]
    rank = scenario_rank((post - pre).abs())
    scores = torch.zeros_like(rank)
    for u, v in edges.T.tolist():
        graph.remove_edge(u, v)
        sides = [sorted(nx.node_connected_component(graph, node)) for node in (u, v)]
        left, right = [
            torch.stack((pre[:, node], post[:, node], rank[:, side].mean(dim=1)), dim=-1)
            for node, side in zip((u, v), sides)
        ]
        lr, rl = torch.cat((left, right), -1), torch.cat((right, left), -1)
        a = torch.cat([fn(lr[:, g]) - fn(rl[:, g]) for g, fn in enumerate(model.functions)], -1)
        scores[:, sides[0]] -= a[:, None]
        scores[:, sides[1]] += a[:, None]
        graph.add_edge(u, v)
    return scores.sum(-1) - scores.amax(-1) if model.trim else scores.sum(-1)


@pytest.mark.parametrize("trim", [False, True])
def test_scores_and_gradients_match_direct_cuts(trim):
    torch.manual_seed(42)
    edges = torch.tensor([[2, 3, 0, 4, 1], [0, 2, 1, 2, 5]])
    x = torch.rand(2, 6, 9)
    model = EdgeCutScorer(hidden_dim=8, trim=trim)
    expected = direct(model, x, edges)
    actual = model.encode(x, edges)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    for fast, slow in zip(
        torch.autograd.grad(actual, tuple(model.parameters()), grad),
        torch.autograd.grad(expected, tuple(model.parameters()), grad),
    ):
        torch.testing.assert_close(fast, slow, atol=2e-6, rtol=1e-5)
    reverse = edges.flip((0, 1))
    torch.testing.assert_close(model.encode(x, torch.cat((reverse, edges), 1)), expected)
    perm = torch.tensor([4, 0, 1, 5, 3, 2])
    torch.testing.assert_close(model.encode(x[:, perm], perm.argsort()[reverse]), expected[:, perm])
    torch.testing.assert_close(model.encode(x[0], edges), expected[0])
