"""Regression cases for fit-only calibration and opt-in robustness features."""

from pathlib import Path

import numpy as np
import torch

from data.graphs import FeederGraph
from data.loaders import ScenarioBatch
from models.proposed.contrast_gnn import ContrastGnn, scenario_rank
from training.dataset import FeederCache, ScenarioGraphDataset
from training.robustness import fit_robustness_calibration


def test_deadband_zero_matches_exact_ranks_and_nonzero_treats_near_values_as_ties():
    values = torch.tensor([[[0.0, 2.0], [0.1, 2.0], [1.0, 0.0]]])
    expected = torch.tensor([[[1 / 3, 2 / 3], [1 / 3, 2 / 3], [5 / 6, 1 / 6]]])
    torch.testing.assert_close(scenario_rank(values), scenario_rank(values, torch.zeros(2)), rtol=0, atol=0)
    deadband = torch.tensor([0.2, 0.0])
    torch.testing.assert_close(scenario_rank(values, deadband), expected)
    permutation = torch.tensor([2, 0, 1])
    torch.testing.assert_close(scenario_rank(values[:, permutation], deadband), expected[:, permutation])


def test_measurement_augmentation_is_seeded_isolated_and_train_only():
    settings = {"noise_augment": True, "noise_rms": {"feeder": [1.0] * 8}, "noise_seed": 1042}
    first = ContrastGnn(graph_layers=0, **settings)
    second = ContrastGnn(graph_layers=0, **settings)
    x = torch.ones((64, 4, 9))
    original = x.clone()
    before = torch.random.get_rng_state()
    noisy = first.augment_measurement_noise(x, "feeder")
    torch.testing.assert_close(noisy, second.augment_measurement_noise(x, "feeder"), rtol=0, atol=0)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert (noisy[..., :8] == x[..., :8]).all(dim=(1, 2)).any()
    assert (noisy[..., :8] != x[..., :8]).any()
    assert torch.equal(noisy[..., 8], x[..., 8])
    assert torch.equal(x, original)
    assert first.eval().augment_measurement_noise(x, "feeder") is x


def test_calibration_only_reads_the_fit_rows_of_a_shared_feeder_cache():
    features = np.ones((3, 2, 9), dtype=np.float32)
    features[1, :, :8] = 2
    batch = ScenarioBatch("fit", "SLG", features, np.array([0, 1, 0]), np.zeros(3, dtype=np.int64), Path("fit.pt"))
    adjacency = np.array([[0, 1], [1, 0]])
    graph = FeederGraph("fit", 2, adjacency, adjacency, 1)
    cache = FeederCache(batch, graph, torch.tensor([[0, 1], [1, 0]]))
    dataset = ScenarioGraphDataset.from_parts({("fit", "SLG"): cache}, [("fit", "SLG", i) for i in range(3)])
    fit = dataset.subset(np.array([0, 1]))
    calibration = fit_robustness_calibration(fit, seed=42, deadband=True)
    features[2] = 1e6
    assert calibration == fit_robustness_calibration(fit, seed=42, deadband=True)
    np.testing.assert_allclose(calibration["noise_rms"]["fit"], np.sqrt(2.5))
    assert len(calibration["rank_deadband"]) == 8
    assert all(np.isfinite(width) and width >= 0 for width in calibration["rank_deadband"])

def test_signed_current_rank_preserves_polarity_in_node_and_edge_inputs():
    model = ContrastGnn(hidden_dim=8, heads=1, graph_layers=1, signed_current_rank=True, use_depth=False)
    x = torch.zeros(1, 3, 9)
    x[0, :, 4] = 0.5
    x[0, :, 0] = torch.tensor([0.25, 0.5, 0.75])
    x[0, 0, 8] = 4
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    inputs = {}
    def remember(name):
        def hook(module, args):
            inputs[name] = args[0].detach()
        return hook
    model.num_emb.register_forward_pre_hook(remember("nodes"))
    model.edge_mlp.register_forward_pre_hook(remember("edges"))
    model.eval().encode(x, edges)
    ranks = torch.tensor([1/6, 0.5, 5/6])
    torch.testing.assert_close(inputs["nodes"][0, :, -1], ranks)
    info = model._graph_info(x, edges)
    s, d = info["src"], info["dst"]
    torch.testing.assert_close(inputs["edges"][0, :, -2], ranks[s] - ranks[d])
