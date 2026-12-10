"""Seed numpy and torch for the harness."""

from __future__ import annotations

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed CPU (and CUDA if present) RNGs."""

    if seed < 0:
        raise ValueError("seed must be >= 0")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
