import torch

from models.proposed.peer_fault_features import PeerFaultFeaturesGnn, fault_features
from models.proposed.peer_study import PeerStudyGnn
from models.proposed.sweep_gnn import depth_encoding


def feeder_input():
    edges = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    x = torch.zeros(1, 4, 9)
    x[..., 6] = torch.tensor([0.0, 1.0, 3.0, 2.0])
    x[..., 7] = torch.tensor([3.0, 1.0, 0.0, 2.0])
    x[:, 0, 8] = 4
    info = dict(src=edges[0], dst=edges[1], depth=torch.arange(4, dtype=torch.float32))
    return x, edges, info


def test_fault_features_match_the_local_and_wide_formulas():
    x, _, info = feeder_input()
    actual = fault_features(x, info, ("local_peak", "mean", "joint", "wide", "depth"))
    spatial = torch.tensor([
        [0.5, 0.125, 0.125, 0.125 * 0.875],
        [0.125, 0.375, 0.375, 0.375 * 0.375],
        [0.875, 0.625, 0.625, 0.875 * 0.125],
        [0.5, 0.875, 0.875, 0.625 * 0.625],
    ])
    operator = torch.tensor([[0.5, 0.5, 0, 0], [1/3, 1/3, 1/3, 0], [0, 1/3, 1/3, 1/3], [0, 0, 0.5, 0.5]])
    sag = x[0, :, 6]
    wide = (operator.matrix_power(4) @ sag - sag.mean()) / ((sag - sag.mean()).abs().max() + 1e-6)
    expected = torch.cat((spatial, wide.unsqueeze(-1), depth_encoding(info["depth"])), dim=-1)
    torch.testing.assert_close(actual[0], expected)


def test_constant_signals_do_not_create_spatial_evidence():
    x, _, info = feeder_input()
    x[..., :8] = 0.5
    features = fault_features(x, info, ("local_peak", "mean", "joint", "wide"))
    expected = torch.tensor([0.5, 0.5, 0.5, 0.25, 0.0]).expand_as(features)
    torch.testing.assert_close(features, expected, rtol=0, atol=0)


def test_disabled_and_zero_initialized_features_reproduce_baseline():
    x, edges, _ = feeder_input()
    torch.manual_seed(42)
    original = PeerStudyGnn(use_depth=False).eval()
    expected = original.encode(x, edges)
    for features in ((), ("local_peak", "mean", "depth", "joint", "wide")):
        torch.manual_seed(42)
        model = PeerFaultFeaturesGnn(use_depth=False, fault_feature_names=features).eval()
        torch.testing.assert_close(model.encode(x, edges), expected, rtol=0, atol=0)
        if not features:
            model.load_state_dict(original.state_dict(), strict=True)
        else:
            model.encode(x, edges)[0, 2].backward()
            assert model.fault_projection.weight.grad.abs().sum() > 0
