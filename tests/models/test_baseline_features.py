"""GAT/SAGE batch bridge, the 43-feature input of the GGNN, and the new config key."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from models.baselines.features import N_RELATIVE_FEATURES, relative_features
from models.baselines.gat import GatControl
from models.baselines.ggnn import ChenGgnn
from models.baselines.sage import GraphSageControl
from models.proposed.contrast_gnn import node_features
from training.experiment import experiment_from_mapping

N_NODES = 7


def _edges() -> torch.Tensor:
    """A path 0-1-...-6 with both directions, like the symmetrised feeder graphs."""

    forward = torch.tensor([[i, i + 1] for i in range(N_NODES - 1)]).t()
    return torch.cat([forward, forward.flip(0)], dim=1)


def _batch(batch_size: int = 3, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    x = torch.rand(batch_size, N_NODES, 9, generator=generator)
    types = torch.tensor([4, 1, 1, 2, 2, 1, 3], dtype=torch.float32)
    x[..., 8] = types
    return x


@pytest.mark.parametrize("model_class", [GatControl, GraphSageControl])
@pytest.mark.parametrize("layers", [1, 3])
def test_batched_logits_equal_one_graph_at_a_time(model_class, layers: int) -> None:
    torch.manual_seed(0)
    model = model_class(hidden_dim=16, graph_layers=layers).eval()
    x, edges = _batch(), _edges()
    with torch.no_grad():
        together = model.encode(x, edges)
        apart = torch.stack([model.encode(x[b], edges) for b in range(x.shape[0])])
    assert tuple(together.shape) == (3, N_NODES)
    torch.testing.assert_close(together, apart, atol=1e-5, rtol=1e-5)


def test_relative_features_match_the_proposed_model_inputs() -> None:
    x = _batch()
    node_type = x[0, :, 8].round().long()
    expected, _, _ = node_features(x, node_type, 11)
    got = relative_features(x)
    assert tuple(got.shape) == (3, N_NODES, N_RELATIVE_FEATURES)
    torch.testing.assert_close(got, expected)


def test_ggnn_relative43_runs_and_raw9_keeps_its_width() -> None:
    x, edges = _batch(), _edges()
    raw = ChenGgnn(hidden_dim=8, message_steps=2)
    relative = ChenGgnn(hidden_dim=8, message_steps=2, feature_set="relative43")
    assert tuple(raw.embed.weight.shape) == (8, 9)
    assert tuple(relative.embed.weight.shape) == (8, N_RELATIVE_FEATURES)
    assert tuple(relative.encode(x, edges).shape) == (3, N_NODES)
    assert torch.isfinite(relative.encode(x, edges)).all()


def test_ggnn_raw9_is_the_default_and_unchanged() -> None:
    torch.manual_seed(1)
    default = ChenGgnn(hidden_dim=8, message_steps=2)
    torch.manual_seed(1)
    explicit = ChenGgnn(hidden_dim=8, message_steps=2, feature_set="raw9")
    x, edges = _batch(), _edges()
    torch.testing.assert_close(default.encode(x, edges), explicit.encode(x, edges))
    assert set(default.state_dict()) == {"embed.weight", "embed.bias", "gru.weight_ih", "gru.weight_hh",
                                         "gru.bias_ih", "gru.bias_hh", "score_head.weight", "score_head.bias"}


def test_unknown_feature_set_is_rejected() -> None:
    with pytest.raises(ValueError):
        ChenGgnn(feature_set="raw10")
    with pytest.raises(ValueError):
        experiment_from_mapping({"model_id": "b1_ggnn", "split": "unseen_feeder", "feature_set": "raw10"},
                                source_path=Path("x.yaml"))


def test_feature_set_key_is_read_from_a_config() -> None:
    spec = experiment_from_mapping({"model_id": "b1_ggnn", "split": "unseen_feeder", "feature_set": "relative43"},
                                   source_path=Path("x.yaml"))
    assert spec.feature_set == "relative43"
    default = experiment_from_mapping({"model_id": "b1_ggnn", "split": "unseen_feeder"}, source_path=Path("x.yaml"))
    assert default.feature_set == "raw9"


def test_graphsage_relative43_runs_and_raw9_keeps_its_width() -> None:
    x, edges = _batch(), _edges()
    raw = GraphSageControl(hidden_dim=8, graph_layers=2)
    relative = GraphSageControl(hidden_dim=8, graph_layers=2, feature_set="relative43")
    assert tuple(raw.convs[0].lin_l.weight.shape) == (8, 9)
    assert tuple(relative.convs[0].lin_l.weight.shape) == (8, N_RELATIVE_FEATURES)
    out = relative.encode(x, edges)
    assert tuple(out.shape) == (3, N_NODES)
    assert torch.isfinite(out).all()


def test_graphsage_batched_logits_equal_one_graph_at_a_time_with_relative43() -> None:
    torch.manual_seed(0)
    model = GraphSageControl(hidden_dim=16, graph_layers=2, feature_set="relative43").eval()
    x, edges = _batch(), _edges()
    with torch.no_grad():
        together = model.encode(x, edges)
        apart = torch.stack([model.encode(x[b], edges) for b in range(x.shape[0])])
    torch.testing.assert_close(together, apart, atol=1e-5, rtol=1e-5)


def test_graphsage_raw9_default_is_unchanged() -> None:
    torch.manual_seed(2)
    default = GraphSageControl(hidden_dim=8, graph_layers=2)
    torch.manual_seed(2)
    explicit = GraphSageControl(hidden_dim=8, graph_layers=2, feature_set="raw9")
    x, edges = _batch(), _edges()
    torch.testing.assert_close(default.encode(x, edges), explicit.encode(x, edges))
    assert default.feature_set == "raw9"


def test_graphsage_rejects_unknown_feature_set() -> None:
    with pytest.raises(ValueError):
        GraphSageControl(feature_set="raw10")


def test_gat_relative43_runs_and_raw9_keeps_its_width() -> None:
    x, edges = _batch(), _edges()
    raw = GatControl(hidden_dim=8, graph_layers=2, heads=4)
    relative = GatControl(hidden_dim=8, graph_layers=2, heads=4, feature_set="relative43")
    assert raw.feature_set == "raw9"
    assert relative.feature_set == "relative43"
    out = relative.encode(x, edges)
    assert tuple(out.shape) == (3, N_NODES)
    assert torch.isfinite(out).all()


def test_gat_batched_logits_equal_one_graph_at_a_time_with_relative43() -> None:
    torch.manual_seed(0)
    model = GatControl(hidden_dim=16, graph_layers=2, heads=4, feature_set="relative43").eval()
    x, edges = _batch(), _edges()
    with torch.no_grad():
        together = model.encode(x, edges)
        apart = torch.stack([model.encode(x[b], edges) for b in range(x.shape[0])])
    torch.testing.assert_close(together, apart, atol=1e-5, rtol=1e-5)


def test_gat_raw9_default_is_unchanged() -> None:
    torch.manual_seed(2)
    default = GatControl(hidden_dim=8, graph_layers=2, heads=4)
    torch.manual_seed(2)
    explicit = GatControl(hidden_dim=8, graph_layers=2, heads=4, feature_set="raw9")
    x, edges = _batch(), _edges()
    torch.testing.assert_close(default.encode(x, edges), explicit.encode(x, edges))
    assert default.feature_set == "raw9"


def test_gat_rejects_unknown_feature_set() -> None:
    with pytest.raises(ValueError):
        GatControl(feature_set="raw10")
