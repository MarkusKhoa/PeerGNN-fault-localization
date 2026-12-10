"""Deep-GCN baseline: Chebyshev stack with a node-wise head, so it runs on feeders of any size."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from models.baselines.deep_gcn import CHEBYSHEV_ORDERS, DeepGcn
from models.baselines.factory import build_scorer
from models.baselines.features import N_RELATIVE_FEATURES
from training.experiment import experiment_from_mapping
from training.probe import count_parameters


def _path_edges(n_nodes: int) -> torch.Tensor:
    forward = torch.tensor([[i, i + 1] for i in range(n_nodes - 1)]).t()
    return torch.cat([forward, forward.flip(0)], dim=1)


def _batch(n_nodes: int, batch_size: int = 3, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    x = torch.rand(batch_size, n_nodes, 9, generator=generator)
    x[..., 8] = torch.tensor([float(i % 4) for i in range(n_nodes)])
    return x


@pytest.mark.parametrize("feature_set", ["raw9", "relative43"])
@pytest.mark.parametrize("layers", [1, 3])
def test_batched_logits_equal_one_graph_at_a_time(feature_set: str, layers: int) -> None:
    torch.manual_seed(0)
    model = DeepGcn(hidden_dim=16, graph_layers=layers, feature_set=feature_set).eval()
    x, edges = _batch(8), _path_edges(8)
    with torch.no_grad():
        together = model.encode(x, edges)
        apart = torch.stack([model.encode(x[b], edges) for b in range(x.shape[0])])
    assert tuple(together.shape) == (3, 8)
    torch.testing.assert_close(together, apart, atol=1e-5, rtol=1e-5)


def test_one_model_scores_feeders_of_different_size() -> None:
    """The adaptation that makes unseen-feeder evaluation possible: no layer depends on the node count."""

    model = DeepGcn(hidden_dim=16, graph_layers=3).eval()
    for n_nodes in (6, 11, 40):
        out = model.encode(_batch(n_nodes), _path_edges(n_nodes))
        assert tuple(out.shape) == (3, n_nodes)
        assert torch.isfinite(out).all()


def test_layer_widths_and_chebyshev_orders_follow_the_paper() -> None:
    model = DeepGcn(hidden_dim=32, graph_layers=3)
    assert CHEBYSHEV_ORDERS == (3, 4, 5)
    assert [conv.lins[0].in_channels for conv in model.convs] == [9, 32, 32]
    assert [len(conv.lins) for conv in model.convs] == [3, 4, 5]
    assert [m.out_features for m in model.head if isinstance(m, torch.nn.Linear)] == [512, 256, 1]
    relative = DeepGcn(hidden_dim=32, graph_layers=1, feature_set="relative43")
    assert relative.convs[0].lins[0].in_channels == N_RELATIVE_FEATURES


def test_every_parameter_gets_a_finite_gradient() -> None:
    model = DeepGcn(hidden_dim=16, graph_layers=3, dropout=0.0)
    x, edges = _batch(9), _path_edges(9)
    targets = torch.tensor([1, 4, 7])
    loss = torch.nn.functional.cross_entropy(model.encode(x, edges), targets)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    assert count_parameters(model) > 0


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        DeepGcn(graph_layers=0)
    with pytest.raises(ValueError):
        DeepGcn(graph_layers=4)
    with pytest.raises(ValueError):
        DeepGcn(feature_set="raw10")
    with pytest.raises(ValueError):
        DeepGcn(in_channels=12, feature_set="relative43")


def test_factory_builds_it_from_a_config_and_grid_overrides_depth() -> None:
    spec = experiment_from_mapping(
        {
            "model_id": "b7_deep_gcn",
            "split": "unseen_feeder_ggnn",
            "feature_set": "relative43",
            "hidden_dim": 32,
            "dropout": 0.5,
            "graph_layers": 3,
        },
        source_path=Path("x.yaml"),
    )
    model = build_scorer(spec, seed=0)
    assert isinstance(model, DeepGcn) and model.graph_layers == 3 and model.feature_set == "relative43"
    shallow = build_scorer(spec, seed=0, overrides={"graph_layers": 1})
    assert shallow.graph_layers == 1
