"""B1 GGNN is a shared-GRU Freitas cell: ~10k params independent of T."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from models.baselines.factory import build_scorer
from models.baselines.ggnn import ChenGgnn
from training.experiment import experiment_from_mapping
from training.graphs_pyg import edge_index_from_undirected, scenario_to_data
from training.probe import count_parameters


def _path_graph(n_nodes: int, target: int):
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for node in range(n_nodes - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    features = np.ones((n_nodes, 9), dtype=np.float32)
    edge_index = edge_index_from_undirected(adjacency)
    return adjacency, scenario_to_data(
        features,
        target,
        edge_index,
        feeder="toy",
        fault_type="SLG",
    )


def test_ggnn_parameter_count_is_between_8k_and_12k() -> None:
    model = ChenGgnn(in_channels=9, hidden_dim=32, message_steps=8)
    n_params = count_parameters(model)
    assert 8_000 <= n_params <= 12_000, n_params
    assert model.gru.input_size == 64
    assert model.gru.hidden_size == 32
    assert not hasattr(model, "ggnn")


def test_ggnn_param_count_identical_for_t4_and_t32() -> None:
    four = ChenGgnn(in_channels=9, hidden_dim=32, message_steps=4)
    thirty_two = ChenGgnn(in_channels=9, hidden_dim=32, message_steps=32)
    n_four = count_parameters(four)
    n_thirty_two = count_parameters(thirty_two)
    assert n_four == n_thirty_two
    assert 8_000 <= n_four <= 12_000


def test_ggnn_t_comes_from_spec_not_a_constant() -> None:
    payload = {
        "model_id": "b1_ggnn",
        "split": "unseen_feeder_ggnn",
        "train": True,
        "epochs": 1,
        "lr": 0.001,
        "hidden_dim": 32,
        "message_steps": 4,
        "n_estimators": 100,
        "negative_ratio": "all",
        "n_jobs": 1,
        "in_channels": 9,
        "dropout": 0.0,
    }
    spec = experiment_from_mapping(payload, source_path=Path("b1_chen_ggnn.yaml"))
    default = build_scorer(spec, seed=0)
    stepped = build_scorer(spec, seed=0, overrides={"T": 16})
    assert default.message_steps == 4
    assert stepped.message_steps == 16
    assert spec.message_steps == 4
    assert count_parameters(default) == count_parameters(stepped)
    assert 8_000 <= count_parameters(default) <= 12_000


def test_ggnn_logits_match_n_nodes() -> None:
    model = ChenGgnn(in_channels=9, hidden_dim=32, message_steps=2)
    model.eval()
    four = model(_path_graph(4, 1)[1])
    six = model(_path_graph(6, 2)[1])
    assert tuple(four.shape) == (4,)
    assert tuple(six.shape) == (6,)
    assert torch.isfinite(four).all()


def test_ggnn_batched_logits_shape() -> None:
    model = ChenGgnn(in_channels=9, hidden_dim=32, message_steps=2)
    model.eval()
    _adjacency, graph = _path_graph(5, 1)
    batched = graph.x.unsqueeze(0).expand(3, -1, -1).contiguous()
    logits = model.encode(batched, graph.edge_index)
    assert tuple(logits.shape) == (3, 5)
    assert torch.isfinite(logits).all()


def test_ggnn_does_not_mask_channel_zero() -> None:
    """Chen min-max channels can be 0; Freitas' attr[:,:,0]!=0 mask must not apply."""

    model = ChenGgnn(in_channels=9, hidden_dim=32, message_steps=2)
    model.eval()
    _adjacency, graph = _path_graph(5, 2)
    features = torch.ones_like(graph.x)
    features[:, 0] = 0.0
    with torch.no_grad():
        logits = model.encode(features, graph.edge_index)
    assert tuple(logits.shape) == (5,)
    assert torch.isfinite(logits).all()
    assert float(logits.std()) > 1e-6


def test_ggnn_edge_index_is_undirected() -> None:
    adjacency, graph = _path_graph(4, 0)
    pairs = {tuple(edge.tolist()) for edge in graph.edge_index.T}
    assert (0, 1) in pairs and (1, 0) in pairs
    assert (adjacency[0, 1] > 0) and (adjacency[1, 0] > 0)
    model = ChenGgnn(in_channels=9, hidden_dim=8, message_steps=2)
    logits = model(graph)
    assert logits.shape[0] == 4
