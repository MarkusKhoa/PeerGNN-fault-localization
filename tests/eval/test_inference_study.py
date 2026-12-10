from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from eval.inference_study import add_measurement_noise, gaussian_noise
from eval.inference_study_report import write_noise_report


def test_paired_draws_are_independent_of_batch_boundaries():
    full = gaussian_noise((10, 5, 8), seed=2026, feeder_index=8, start=0)
    tail = gaussian_noise((4, 5, 8), seed=2026, feeder_index=8, start=6)
    different_feeder = gaussian_noise((4, 5, 8), seed=2026, feeder_index=6, start=6)
    np.testing.assert_array_equal(full[-4:], tail)
    assert not np.array_equal(tail, different_feeder)


def test_snr_calibration_preserves_type_and_clean_input():
    clean = torch.ones((64, 100, 9))
    clean[..., 0] = 0
    clean[..., 8] = 9
    original = clean.clone()
    standard = torch.from_numpy(gaussian_noise((64, 100, 8), seed=2026, feeder_index=8, start=0))
    sigma = clean[..., :8].square().mean(dim=(0, 1)).sqrt() * 10 ** (-30 / 20)
    noisy = add_measurement_noise(clean, standard, sigma)
    signal = clean[..., 1:8].square().mean(dim=(0, 1))
    noise = (noisy[..., 1:8] - clean[..., 1:8]).square().mean(dim=(0, 1))
    torch.testing.assert_close(10 * torch.log10(signal / noise), torch.full((7,), 30.0), rtol=0, atol=0.5)
    assert torch.equal(noisy[..., 0], clean[..., 0])
    assert torch.equal(noisy[..., 8], clean[..., 8])
    assert torch.equal(clean, original)
    assert (noisy[..., 1:8] > 1).any()


def test_noise_summary_averages_draws_before_seed_statistics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("eval.inference_study_report._plot_noise", lambda *args, **kwargs: None)
    scores = pd.DataFrame([
        {"feeder": "DISCOp21", "model": "model", "condition": "30", "training_seed": seed,
         "top1": score, "top1_drop_pp": 100.0 * (0.9 - score), "bbe_hops": 1.0}
        for seed, score in ((42, 0.6), (42, 0.8), (123, 0.9))
    ])
    write_noise_report(tmp_path, scores, smoke=False)
    result = pd.read_csv(tmp_path / "noise_summary.csv").iloc[0]
    assert result["top1_mean"] == pytest.approx(0.8)
    assert result["top1_std"] == pytest.approx(np.std([0.7, 0.9], ddof=1))
    assert result["top1_drop_pp_mean"] == pytest.approx(10)
