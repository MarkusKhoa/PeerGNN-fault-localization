from collections import Counter

import numpy as np
import torch

from data.graphs import all_pairs_hops
from models.proposed.contrast_gnn import ContrastGnn
from models.proposed.peer_study import MeterAttention, PeerStudyGnn, supervised_contrastive_loss
from training.batching import _location_pair_chunks


def test_supcon_promotes_same_location_across_fault_types():
    targets = torch.tensor([0, 0, 1, 1])
    faults = torch.tensor([0, 1, 0, 1])
    spatial = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    fault_specific = spatial.detach()[[0, 2, 1, 3]]
    loss = supervised_contrastive_loss(spatial, targets, faults)
    assert loss < supervised_contrastive_loss(fault_specific, targets, faults)
    loss.backward()
    assert torch.isfinite(spatial.grad).all()
    assert supervised_contrastive_loss(spatial[:1], targets[:1]).item() == 0
    assert supervised_contrastive_loss(spatial[:2], targets[:2]).item() == 0


def test_cross_type_sampler_keeps_pairs_together_and_retains_every_event():
    class Dataset:
        faults = ("SLG", "LL", "SLG", "LL", "SLG")

        def record(self, index):
            return "feeder", self.faults[index], index

        def feeder_cache(self, feeder, fault):
            from types import SimpleNamespace

            return SimpleNamespace(batch=SimpleNamespace(targets=[0, 0, 1, 1, 2]))

    chunks = _location_pair_chunks(Dataset(), [0, 1, 2, 3, 4], 4, "cross", np.random.default_rng(5))
    assert Counter(index for chunk in chunks for index in chunk) == Counter(range(5))
    for pair in ({0, 1}, {2, 3}):
        assert any(pair <= set(chunk) for chunk in chunks)


def inputs(edges, width):
    adjacency = np.zeros((width, width), dtype=np.uint8)
    for a, b in edges:
        adjacency[a, b] = adjacency[b, a] = 1
    return torch.tensor(np.vstack(np.nonzero(adjacency))), adjacency


def test_meter_hop_bias_breaks_local_ties_only_when_meter_context_distinguishes():
    torch.manual_seed(21)
    # Two branches with matching local topology and two meters beyond the candidates' two hops.
    edges, adjacency = inputs([(0, 1), (0, 7), *zip(range(1, 6), range(2, 7)),
                               *zip(range(7, 12), range(8, 13))], 13)
    meters = torch.tensor([6, 12])
    observed = torch.isin(torch.arange(13), meters)
    hops = torch.from_numpy(all_pairs_hops(adjacency)[:, meters]).float()
    model = ContrastGnn(use_depth=False, hidden_dim=16, sparse_observations=True).eval()
    content = MeterAttention(16, 4, hop_bias=False).eval()
    biased = MeterAttention(16, 4, hop_bias=True).eval()
    biased.load_state_dict({**content.state_dict(), "hop_strength": biased.hop_strength})
    x = torch.ones(1, 13, 9)
    x[..., -1] = 0
    x[:, 0, -1] = 4
    with torch.no_grad():
        symmetric, _ = model._hidden(x, edges, observed=observed)
        output = biased(symmetric, meters, hops)
        torch.testing.assert_close(output[:, 2], output[:, 8])

        x[:, 6, :8] = 0.2
        distinguishable, _ = model._hidden(x, edges, observed=observed)
        torch.testing.assert_close(distinguishable[:, 2], distinguishable[:, 8])
        tied = content(distinguishable, meters, hops)
        torch.testing.assert_close(tied[:, 2], tied[:, 8])
        output = biased(distinguishable, meters, hops)
        assert not torch.allclose(output[:, 2], output[:, 8])


def test_sparse_model_ignores_hidden_measurements_and_is_equivariant():
    torch.manual_seed(17)
    edges, _ = inputs(list(zip(range(19), range(1, 20))), 20)
    x = torch.rand(2, 20, 9)
    x[..., -1] = 0
    x[:, 0, -1] = 4
    model = PeerStudyGnn(use_depth=False, hidden_dim=16, meters="hops").eval()
    with torch.no_grad():
        expected = model.encode(x, edges)
        hidden = ~model._meter_info(x, edges)["observed"]
        changed = x.clone()
        changed[:, hidden, :8] = torch.nan
        torch.testing.assert_close(model.encode(changed, edges), expected)

        perm = torch.randperm(20)
        permuted_edges = perm.argsort()[edges]
        torch.testing.assert_close(model.encode(x[:, perm], permuted_edges), expected[:, perm])
