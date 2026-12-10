from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.proposed import contrast_gnn
from models.proposed.contrast_gnn import ContrastGnn, contrast_quantities
from models.proposed.peer_expert_fusion import PeerExpertFusion
from models.proposed.peer_noise_inference import PeerNoiseInference
from models.proposed.peer_snapshot_denoise import denoise_snapshot, has_estimable_tail


def test_routing_matches_separate_branches_for_graph_and_mixed_batch():
    torch.manual_seed(15)
    backbone = ContrastGnn(use_depth=False, graph_layers=0, hidden_dim=16, heads=2,
                           numeric_embedding="linear", dropout=0)
    model = PeerNoiseInference(backbone)
    x = torch.rand(3, 40, 9)
    x[..., 8] = 0
    x[:, -1, 8] = 4
    x[0, :18, 0] = -0.02
    x[2, :17, 0] = 1.02
    edges = torch.empty((2, 0), dtype=torch.long)
    assert has_estimable_tail(x.numpy()).tolist() == [True, False, True]
    mixed = model.encode(x, edges)
    with torch.inference_mode():
        restored = np.stack([denoise_snapshot(x[i].numpy()) for i in (0, 2)])
        torch.testing.assert_close(mixed[[0, 2]], backbone.encode(torch.from_numpy(restored), edges))
        torch.testing.assert_close(mixed[1:2], model.encode_clean(x[1:2], edges))
        torch.testing.assert_close(mixed[1], model(SimpleNamespace(x=x[1], edge_index=edges)))
    assert not mixed.requires_grad


def test_type_normalization_respects_each_snapshots_node_order():
    torch.manual_seed(139)
    model = PeerNoiseInference(ContrastGnn(graph_layers=0, use_depth=False, hidden_dim=16, heads=2,
                                           numeric_embedding="linear", dropout=0))
    x = torch.rand(2, 32, 9)
    x[..., 8] = torch.arange(32) % 3
    edges = torch.empty((2, 0), dtype=torch.long)
    order = torch.randperm(32)
    original = model.encode(x, edges)
    torch.testing.assert_close(model.encode(x[:, order], edges), original[:, order], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("n_nodes", [41, 4200])
def test_sobol_moments_match_the_direction_loop(n_nodes):
    torch.manual_seed(192)
    model = PeerNoiseInference(ContrastGnn(graph_layers=0, use_depth=False))
    x = torch.rand(2, n_nodes, 9)
    x[..., 8] = torch.arange(n_nodes) % 4
    x[:, -1, 8] = 8  # A group with one node.
    values = x[..., :8]
    sigma = 0.01 * values.square().mean(dim=1, keepdim=True).sqrt()
    groups = x[0, :, 8].long()
    membership = torch.nn.functional.one_hot(groups, model.backbone.n_types).to(x)
    count = membership.sum(0)
    denominator = count.clamp_min(1)[None, :, None]
    anchor = torch.einsum("bnc,ng->bgc", contrast_quantities(x), membership) / denominator
    mean = torch.zeros_like(values)
    second = torch.zeros_like(values)
    for direction in model.directions:
        centered = contrast_quantities(values + sigma * direction) - anchor[:, groups]
        mean += centered
        second += centered.square()
    mean /= len(model.directions)
    second /= len(model.directions)
    group_mean = torch.einsum("bnc,ng->bgc", mean, membership) / denominator
    group_second = torch.einsum("bnc,ng->bgc", second, membership) / denominator
    std = (group_second - group_mean.square()).clamp_min(0).sqrt()
    expected = ((mean - group_mean[:, groups]) / (std[:, groups] + 1e-6)).clamp(-10, 10)
    expected = expected.masked_fill((count[groups] < 2)[None, :, None], 0)
    torch.testing.assert_close(model._expected_type_z(x), expected, rtol=1e-4, atol=1e-5)


def test_fusion_shares_features_and_matches_independent_experts(monkeypatch):
    torch.manual_seed(29)
    settings = dict(use_depth=False, graph_layers=1, hidden_dim=16, heads=2, dropout=0)
    model = PeerExpertFusion(
        ContrastGnn(numeric_embedding="linear", **settings), ContrastGnn(**settings),
        ContrastGnn(**settings), agreement_gate=True, hop_penalty=True,
    )
    x = torch.rand(3, 40, 9)
    x[..., 8] = 0
    x[:, 0, 8] = 4
    x[1, 1:14, 0] = -0.04
    path = torch.stack([torch.arange(39), torch.arange(1, 40)])
    edges = torch.cat([path, path.flip(0)], dim=1)
    node_features = contrast_gnn.node_features
    calls = []

    def count_features(*args, **kwargs):
        calls.append(1)
        return node_features(*args, **kwargs)

    monkeypatch.setattr(contrast_gnn, "node_features", count_features)
    shared = model.encode(x, edges)
    assert len(calls) == 1
    single = model.encode(x[0], edges)
    monkeypatch.setattr(model, "_can_share_node_inputs", lambda _: False)
    torch.testing.assert_close(shared, model.encode(x, edges), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(single, model.encode(x[0], edges), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("tail_count, group_size, denoised", [(11, 24, False), (12, 23, False), (12, 24, True)])
def test_denoise_preserves_tail_and_group_thresholds(tail_count, group_size, denoised):
    x = np.zeros((group_size, 9), dtype=np.float32)
    x[:tail_count, 0] = -0.04
    assert bool(has_estimable_tail(x)) == (tail_count >= 12)
    restored = denoise_snapshot(x)
    assert bool(np.any(restored != x)) == denoised


@pytest.mark.parametrize("backend, options", [
    ("cpu", {}),
    ("cpu", {"packed": True}),
    pytest.param("cuda", {"cuda_graph": True},
                 marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_prepared_fusion_matches_reference_and_keeps_outputs(backend, options):
    torch.manual_seed(73)
    settings = dict(use_depth=False, graph_layers=1, hidden_dim=16, heads=2, dropout=0)
    model = PeerExpertFusion(
        ContrastGnn(numeric_embedding="linear", **settings), ContrastGnn(**settings),
        ContrastGnn(**settings), agreement_gate=True, hop_penalty=backend == "cpu",
    ).to(backend)
    x = torch.rand(2, 40, 9)
    x[..., 8] = 0
    x[:, 0, 8] = 4
    x[1, 1:15, 0] = 1.04
    path = torch.stack([torch.arange(39), torch.arange(1, 40)])
    edges = torch.cat([path, path.flip(0)], dim=1)
    device_edges = edges.to(backend)
    expected = [model.encode(sample.to(backend), device_edges) for sample in x]
    runner = model.prepare_inference(edges, x[0, :, 8], **options)
    actual = [runner.encode(sample) for sample in x]
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    runner.encode(x[0])
    for result, scores in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, scores, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(result.argsort(descending=True)[:5], scores.argsort(descending=True)[:5])
    torch.testing.assert_close(runner.encode(x[0]), expected[0], rtol=1e-4, atol=1e-5)
    if backend == "cuda":
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            scores = runner.encode(x[1])
        stream.synchronize()
        torch.testing.assert_close(scores, expected[1], rtol=1e-4, atol=1e-5)
    x[0, 1, 8] = 4
    with pytest.raises(ValueError, match="node types"):
        runner.encode(x[0])
