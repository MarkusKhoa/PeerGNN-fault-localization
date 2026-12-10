"""Device resolver must honour auto/cpu/cuda contracts."""

from __future__ import annotations

import pytest
import torch

from training.device import resolve_device


def test_cpu_spec_returns_cpu() -> None:
    assert resolve_device("cpu").type == "cpu"


def test_auto_returns_cuda_or_cpu() -> None:
    device = resolve_device("auto")
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert device.type == expected


def test_unknown_device_raises() -> None:
    with pytest.raises(ValueError, match="unknown device"):
        resolve_device("tpu")


def test_cuda_without_gpu_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="cuda"):
        resolve_device("cuda")
