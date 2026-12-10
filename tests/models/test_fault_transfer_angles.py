import pytest
import torch

from models.proposed.contrast_gnn import ContrastGnn


@pytest.mark.parametrize("angle_block", [False, True])
def test_masked_predictions_independent_of_all_angles(angle_block):
    model = ContrastGnn(angle_mode="masked", angle_block=angle_block, use_depth=False).eval()
    graph = torch.tensor([[0, 1, 2, 1], [1, 2, 1, 0]])
    x = torch.rand(2, 3, 9)
    changed = x.clone()
    changed[..., 1:8:2] = 100 * torch.rand_like(changed[..., 1:8:2])
    with torch.no_grad():
        torch.testing.assert_close(model.encode(x, graph), model.encode(changed, graph), rtol=0, atol=0)


def test_dropout_draws_once_per_event_only_at_training_and_preserves_other_signals():
    model = ContrastGnn(angle_mode="dropout30", angle_seed=42)
    x = torch.ones(200, 7, 9)
    state = torch.random.get_rng_state()
    masked = model.mask_angles(x)
    dropped = masked[..., 1:8:2].eq(0)
    per_event = dropped[:, 0, 0]
    assert torch.equal(dropped, per_event[:, None, None].expand_as(dropped))
    assert 0.20 < per_event.float().mean() < 0.40
    assert torch.equal(x, torch.ones_like(x))
    assert torch.equal(x[..., ::2], masked[..., ::2])
    assert torch.equal(state, torch.random.get_rng_state())
    assert model.eval().mask_angles(x) is x
    assert ContrastGnn().train().mask_angles(x) is x
