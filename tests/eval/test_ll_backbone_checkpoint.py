import torch

from scripts import run_ll_backbone_compare as comparison


def test_scoring_restores_trained_weights(tmp_path, monkeypatch):
    trained = torch.nn.Linear(3, 2)
    with torch.no_grad():
        trained.weight.fill_(5)
        trained.bias.fill_(7)
    path = tmp_path / "checkpoint.pt"
    torch.save({"state": trained.state_dict(), "calibration": {}}, path)
    monkeypatch.setattr(comparison, "model_for", lambda *args: torch.nn.Linear(3, 2))

    restored = comparison.restore_model(path, None, None, "LLG", "GAT f43", 42, torch.device("cpu"))

    assert not restored.training
    torch.testing.assert_close(restored.weight, trained.weight)
    torch.testing.assert_close(restored.bias, trained.bias)
