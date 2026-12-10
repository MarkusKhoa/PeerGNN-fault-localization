"""Shared scoring protocol for B0–B6 and later proposed models."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import torch
from torch_geometric.data import Data


@runtime_checkable
class NodeScorer(Protocol):
    """Inductive per-node scorer. Output length equals n_nodes of that graph."""

    def score(self, graph: Data) -> np.ndarray | torch.Tensor:
        """Return logits or probabilities of shape [n_nodes]."""


def as_numpy_scores(values: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert a score vector to float64 numpy."""

    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(values, dtype=np.float64)
