"""Seeding must be deterministic on CPU tensors."""

from __future__ import annotations

import torch

from training.seeds import seed_everything


def test_seed_everything_repeats_cpu_draw() -> None:
    seed_everything(0)
    first = torch.randn(4)
    seed_everything(0)
    second = torch.randn(4)
    assert torch.allclose(first, second)
