"""Add Gaussian noise to the eight released electrical channels."""

from __future__ import annotations

import numpy as np
import torch


def gaussian_noise(
    shape: tuple[int, int, int], *, seed: int, feeder_index: int, start: int
) -> np.ndarray:
    """Index independent draws by scenario so retries and batching preserve them."""
    draws = np.empty(shape, dtype=np.float32)
    for offset, row in enumerate(draws):
        rng = np.random.default_rng([seed, feeder_index, start + offset])
        rng.standard_normal(size=row.shape, dtype=np.float32, out=row)
    return draws


def add_measurement_noise(clean: torch.Tensor, standard_noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    noisy = clean.clone()
    noisy[..., :8].addcmul_(standard_noise, sigma)
    return noisy


def augment_measurements(
    clean: torch.Tensor, channel_rms: list[float], generator: torch.Generator,
    min_db: float = 35.0,
) -> torch.Tensor:
    """PeerGNN's training policy, applied to raw channels before feature construction."""
    shape = (clean.shape[0], 1, 1)
    selected = torch.rand(shape, device=clean.device, generator=generator) < 0.5
    snr = min_db + (45.0 - min_db) * torch.rand(shape, device=clean.device, generator=generator)
    sigma = (clean.new_tensor(channel_rms) * 10.0 ** (-snr / 20.0) * selected).to(clean.dtype)
    draws = torch.randn(clean[..., :8].shape, device=clean.device, dtype=clean.dtype, generator=generator)
    return add_measurement_noise(clean, draws, sigma)
