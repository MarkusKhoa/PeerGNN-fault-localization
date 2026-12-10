"""ContrastGnn: shapes, per-scenario independence, node-permutation equivariance, graph use, input features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from models.proposed.contrast_gnn import (
    N_ANGLE,
    N_FEATURES,
    ContrastGnn,
    angle_features,
    neighbour_max,
    node_features,
    scenario_rank,
    within_group_z,
)

PARENTS_A = [-1, 0, 0, 1, 1, 2, 2]
PARENTS_B = [-1, 0, 1, 2, 3, 4, 5]  # same nodes, a path instead of a binary tree
TYPES = [4, 0, 5, 2, 2, 10, 2]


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


def test_type_z_override_matches_native_features_for_single_and_batched_graphs():
    model = _model().eval()
    x = _features()
    edges = _edges(PARENTS_A)
    feats, q, _ = node_features(x, x[0,:,8].long(), model.n_types)
    type_z = feats[..., -q.shape[-1]:]
    with torch.no_grad():
        torch.testing.assert_close(model.encode(x,edges,type_z=type_z), model.encode(x,edges))
        torch.testing.assert_close(model.encode(x[0],edges,type_z=type_z[0]), model.encode(x[0],edges))


def test_device_loss_uses_probability_mass_of_true_device_type():
    x = _features()
    edges = _edges(PARENTS_A)
    targets = torch.tensor([0, 3, 6])
    model = _model(device_loss_weight=1.0).eval()
    criterion = torch.nn.CrossEntropyLoss()
    logits = model.encode(x, edges)
    probs = logits.softmax(dim=1)
    kinds = x[0,:,8]
    expected = -torch.stack([probs[i,kinds == kinds[t]].sum() for i,t in enumerate(targets)]).log().mean()
    loss, ce = model.training_loss(x, edges, targets, "test", criterion)
    torch.testing.assert_close(loss-ce, expected)
    loss.backward()
    assert model.has_training_loss


def _model(**kwargs) -> ContrastGnn:
    torch.manual_seed(0)
    return ContrastGnn(**kwargs).eval()


def test_output_shapes() -> None:
    model, x, edges = _model(), _features(), _edges(PARENTS_A)
    assert model.encode(x, edges).shape == (3, 7)
    assert model.encode(x[0], edges).shape == (7,)


def test_scenarios_in_a_batch_are_independent() -> None:
    model, x, edges = _model(), _features(), _edges(PARENTS_A)
    together = model.encode(x, edges)
    for i in range(x.shape[0]):
        assert torch.allclose(together[i], model.encode(x[i : i + 1], edges)[0], atol=1e-5)


def test_node_permutation_equivariance() -> None:
    model, x, edges = _model(), _features(), _edges(PARENTS_A)
    perm = torch.tensor([3, 0, 6, 1, 5, 2, 4])  # new position i holds old node perm[i]
    inverse = torch.argsort(perm)
    permuted_edges = inverse[edges]
    out = model.encode(x, edges)
    out_perm = model.encode(x[:, perm], permuted_edges)
    assert torch.allclose(out_perm, out[:, perm], atol=1e-5)


def test_no_graph_control_ignores_edges_and_default_uses_them() -> None:
    x = _features()
    no_graph = _model(graph_layers=0, use_depth=False)
    assert torch.allclose(no_graph.encode(x, _edges(PARENTS_A)), no_graph.encode(x, _edges(PARENTS_B)))
    full = _model()
    assert not torch.allclose(full.encode(x, _edges(PARENTS_A)), full.encode(x, _edges(PARENTS_B)), atol=1e-4)


def test_scenario_rank_is_tie_aware_and_in_unit_interval() -> None:
    q = torch.tensor([[[1.0], [1.0], [3.0], [0.0]]])
    rank = scenario_rank(q)[0, :, 0]
    assert rank[0] == rank[1]
    assert torch.all((rank > 0) & (rank < 1))
    assert rank[3] < rank[0] < rank[2]


def test_within_group_z_is_zero_for_single_node_groups() -> None:
    q = torch.tensor([[[1.0], [2.0], [5.0]]])
    groups = torch.tensor([0, 0, 1])
    z = within_group_z(q, groups, 2)[0, :, 0]
    assert z[2] == 0.0
    assert torch.allclose(z[:2], torch.tensor([-1.0, 1.0]), atol=1e-4)


def test_node_features_are_finite_on_degenerate_inputs() -> None:
    x = torch.zeros(2, 7, 9)
    x[..., 8] = torch.tensor(TYPES, dtype=torch.float32)
    feats, _, _ = node_features(x, torch.tensor(TYPES), 11)
    assert feats.shape == (2, 7, N_FEATURES)
    assert torch.isfinite(feats).all()


def test_every_parameter_receives_a_gradient() -> None:
    model = ContrastGnn().train()
    logits = model.encode(_features(), _edges(PARENTS_A))
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 3, 6])).backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_parameter_counts() -> None:
    assert sum(p.numel() for p in ContrastGnn().parameters()) == 162481
    assert sum(p.numel() for p in ContrastGnn(graph_layers=0, use_depth=False).parameters()) == 69553


def test_rejects_bad_configuration() -> None:
    with pytest.raises(ValueError):
        ContrastGnn(in_channels=8)
    with pytest.raises(ValueError):
        ContrastGnn(hidden_dim=30, heads=4)
    with pytest.raises(ValueError):
        ContrastGnn(numeric_embedding="spline")


def test_neighbour_max_on_a_small_tree() -> None:
    edges = _edges(PARENTS_A)
    q = torch.tensor([[[0.0], [5.0], [1.0], [2.0], [7.0], [3.0], [-1.0]]])
    peak = neighbour_max(q, edges[0], edges[1])[0, :, 0]
    # 0: {1,2}; 1: {0,3,4}; 2: {0,5,6}; 3: {1}; 4: {1}; 5: {2}; 6: {2}
    assert peak.tolist() == [5.0, 7.0, 3.0, 5.0, 5.0, 1.0, 1.0]


def test_angle_block_shapes_finite_and_default_off() -> None:
    x, edges = _features(), _edges(PARENTS_A)
    assert _model().n_input_features == N_FEATURES
    model = _model(angle_block=True)
    assert model.n_input_features == N_FEATURES + N_ANGLE
    feats = angle_features(x, torch.tensor(TYPES), 11, edges[0], edges[1])
    assert feats.shape == (3, 7, N_ANGLE) and torch.isfinite(feats).all()
    zeros = torch.zeros(2, 7, 9)
    zeros[..., 8] = torch.tensor(TYPES, dtype=torch.float32)
    assert torch.isfinite(model.encode(zeros, edges)).all()


def test_angle_block_equivariance_and_batch_independence() -> None:
    model, x, edges = _model(angle_block=True), _features(), _edges(PARENTS_A)
    out = model.encode(x, edges)
    for i in range(x.shape[0]):
        assert torch.allclose(out[i], model.encode(x[i : i + 1], edges)[0], atol=1e-5)
    perm = torch.tensor([3, 0, 6, 1, 5, 2, 4])
    out_perm = model.encode(x[:, perm], torch.argsort(perm)[edges])
    assert torch.allclose(out_perm, out[:, perm], atol=1e-5)


def test_angle_block_does_not_see_labels_or_other_scenarios() -> None:
    # Changing scenario 1 must not move the angle features of scenario 0 (no cross-scenario statistics).
    x, edges = _features(), _edges(PARENTS_A)
    groups = torch.tensor(TYPES)
    before = angle_features(x, groups, 11, edges[0], edges[1])[0]
    x2 = x.clone()
    x2[1, :, :8] = torch.rand(7, 8)
    after = angle_features(x2, groups, 11, edges[0], edges[1])[0]
    assert torch.equal(before, after)


def test_factory_passes_angle_block() -> None:
    from models.baselines.factory import build_scorer
    from training.experiment import experiment_from_mapping

    spec = experiment_from_mapping(
        {"model_id": "contrast_gnn", "split": "size_transfer", "train": False, "angle_block": True},
        source_path=Path("contrast_angle.yaml"),
    )
    assert build_scorer(spec, seed=0, overrides={}).angle_block


def test_scale_augment_changes_only_scale_sensitive_features() -> None:
    torch.manual_seed(1)
    model, x = _model(scale_augment=0.7), _features()
    aug = model.augment_scale(x)
    assert not torch.allclose(aug, x)
    assert torch.equal(aug[..., [1, 3, 5, 7, 8]], x[..., [1, 3, 5, 7, 8]])  # angles and node type untouched
    ratio_i = aug[..., 0] / x[..., 0]
    assert torch.allclose(ratio_i, aug[..., 4] / x[..., 4], atol=1e-5)  # fault and prefault share one factor
    groups = torch.tensor(TYPES)
    feats, _, rank = node_features(x, groups, 11)
    feats_aug, _, rank_aug = node_features(aug, groups, 11)
    assert torch.allclose(rank, rank_aug)  # within-scenario ranks are scale invariant
    exact = [19 + 8 + k for k in (0, 1, 2, 3, 4, 7)]  # max-normalised; the two log ratios (5, 6) move a little via eps
    assert torch.allclose(feats[..., exact], feats_aug[..., exact], atol=1e-4)


def test_default_model_has_no_training_extras_and_eval_never_augments() -> None:
    assert not _model().has_training_loss
    model = _model(scale_augment=0.5, align_weight=0.1)
    assert model.has_training_loss
    x, edges = _features(), _edges(PARENTS_A)
    assert torch.equal(model.encode(x, edges), model.encode(x, edges))  # encode() is deterministic, no augmentation


def test_training_loss_equals_cross_entropy_when_extras_are_off() -> None:
    model, x, edges = _model(), _features(), _edges(PARENTS_A)
    targets = torch.tensor([0, 3, 6])
    criterion = torch.nn.CrossEntropyLoss()
    total, ce = model.training_loss(x, edges, targets, "IEEE34", criterion)
    assert torch.allclose(total, ce)
    assert torch.allclose(ce, criterion(model.encode(x, edges), targets))


def test_alignment_loss_needs_another_feeder_and_back_propagates() -> None:
    model = ContrastGnn(align_weight=1.0).train()
    edges, targets, criterion = _edges(PARENTS_A), torch.tensor([0, 3, 6]), torch.nn.CrossEntropyLoss()
    total, ce = model.training_loss(_features(seed=0), edges, targets, "IEEE34", criterion)
    assert torch.allclose(total, ce)  # first feeder: nothing to align to yet
    x_other = _features(seed=1) * 3.0
    x_other[..., 8] = torch.tensor(TYPES, dtype=torch.float32)
    total, ce = model.training_loss(x_other, edges, targets, "IEEE123", criterion)
    assert float(total - ce) > 0.0
    total.backward()
    assert model.in_proj.weight.grad is not None and model.in_proj.weight.grad.abs().sum() > 0
    assert set(model._domain_stats) == {"IEEE34", "IEEE123"}  # noqa: SLF001


def test_factory_passes_invariance_options() -> None:
    from models.baselines.factory import build_scorer
    from training.experiment import experiment_from_mapping

    spec = experiment_from_mapping(
        {"model_id": "contrast_gnn", "split": "size_transfer", "train": False, "scale_augment": 0.5, "align_weight": 0.1},
        source_path=Path("contrast_inv.yaml"),
    )
    model = build_scorer(spec, seed=0, overrides={})
    assert model.scale_augment == 0.5 and model.align_weight == 0.1


def test_factory_builds_from_experiment_spec() -> None:
    from models.baselines.factory import build_scorer
    from training.experiment import experiment_from_mapping

    spec = experiment_from_mapping(
        {"model_id": "contrast_gnn", "split": "unseen_feeder", "train": False, "hidden_dim": 64, "dropout": 0.1,
         "graph_layers": 2, "numeric_embedding": "linear", "virtual_node": False},
        source_path=Path("contrast.yaml"),
    )
    model = build_scorer(spec, seed=0, overrides={"graph_layers": 3})
    assert isinstance(model, ContrastGnn)
    assert model.graph_layers == 3 and model.numeric_embedding == "linear" and not model.virtual_node
    assert np.isclose(model.readout[3].p, 0.1)
