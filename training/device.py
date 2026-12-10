"""Resolve the Step 3 compute device from YAML."""

from __future__ import annotations

import torch


def resolve_device(spec: str) -> torch.device:
    """Return cpu, cuda, or auto (cuda if available)."""

    token = spec.strip().lower()
    if token == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if token == "cpu":
        return torch.device("cpu")
    if token == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device is cuda but torch.cuda.is_available() is False")
        return torch.device("cuda")
    raise ValueError(f"unknown device spec {spec!r}")
