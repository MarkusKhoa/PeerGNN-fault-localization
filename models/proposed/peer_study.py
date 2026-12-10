"""Experimental losses and sparse observations for PeerGNN."""

from __future__ import annotations

from collections import deque
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from models.proposed.contrast_gnn import SOURCE_TYPE, TYPE_CHANNEL, ContrastGnn


def supervised_contrastive_loss(
    embedding: torch.Tensor, targets: torch.Tensor, fault_types: torch.Tensor | None = None,
    *, temperature: float = 0.1,
) -> torch.Tensor:
    """Same-location positives and other-location negatives within one feeder."""
    same_location = targets[:, None] == targets[None, :]
    positive = same_location & ~torch.eye(len(targets), dtype=torch.bool, device=targets.device)
    if fault_types is not None:
        positive = positive & (fault_types[:, None] != fault_types[None, :])
    negative = ~same_location
    valid = positive.any(dim=1) & negative.any(dim=1)
    if not valid.any():
        return embedding.sum() * 0
    embedding = F.normalize(embedding, dim=-1)
    similarities = (embedding[valid] @ embedding.T) / temperature
    allowed = (positive | negative)[valid]
    log_probs = similarities - similarities.masked_fill(~allowed, -torch.inf).logsumexp(1, keepdim=True)
    positive = positive[valid]
    return -(log_probs.masked_fill(~positive, 0).sum(1) / positive.sum(1)).mean()


def meter_layout(node_types: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Place at most 16 meters on buses using topology and the static source type."""
    neighbors: list[list[int]] = [[] for _ in node_types]
    for start, end in edges.T:
        neighbors[start].append(int(end))
        neighbors[end].append(int(start))

    def distances(start: int) -> np.ndarray:
        hops = np.full(len(node_types), -1, dtype=np.int32)
        hops[start] = 0
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for neighbor in neighbors[node]:
                if hops[neighbor] == -1:
                    hops[neighbor] = hops[node] + 1
                    queue.append(neighbor)
        if (hops < 0).any():
            raise ValueError("meter placement requires a connected feeder")
        return hops

    buses = np.flatnonzero(node_types == 0)
    if not buses.size:
        raise ValueError("meter placement requires at least one bus")
    sources = np.flatnonzero(node_types == SOURCE_TYPE)
    root = int(sources[0]) if sources.size else 0
    nearest_bus = int(buses[distances(root)[buses].argmin()])
    meters = [nearest_bus]
    columns = [distances(nearest_bus)]
    nearest = columns[0].copy()
    count = min(16, max(1, math.ceil(buses.size / 10)))
    for _ in range(1, count):
        meter = int(buses[nearest[buses].argmax()])
        meters.append(meter)
        columns.append(distances(meter))
        nearest = np.minimum(nearest, columns[-1])
    return np.asarray(meters, dtype=np.int64), np.column_stack(columns)


class MeterAttention(nn.Module):
    """One residual cross-attention layer from graph nodes to the meter nodes."""

    def __init__(self, hidden_dim: int, heads: int, *, hop_bias: bool) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key_value = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.hop_strength = nn.Parameter(torch.zeros(heads)) if hop_bias else None

    def forward(self, h: torch.Tensor, meters: torch.Tensor, hops: torch.Tensor) -> torch.Tensor:
        batch, nodes, width = h.shape
        per_head = width // self.heads
        norm = self.norm(h)
        q = self.query(norm).view(batch, nodes, self.heads, per_head).transpose(1, 2)
        key, value = self.key_value(norm[:, meters]).chunk(2, dim=-1)
        key = key.reshape(batch, -1, self.heads, per_head).transpose(1, 2)
        value = value.reshape(batch, -1, self.heads, per_head).transpose(1, 2)
        scores = (q @ key.transpose(-1, -2)) / math.sqrt(per_head)
        if self.hop_strength is not None:
            scores = scores - F.softplus(self.hop_strength)[None, :, None, None] * hops.log1p()[None, None]
        # Give nodes the option to receive no message, including when there is only one meter.
        weights = F.pad(scores, (0, 1)).softmax(-1)[..., :-1]
        attended = weights @ value
        return h + self.output(attended.transpose(1, 2).reshape(batch, nodes, width))


class PeerStudyGnn(ContrastGnn):
    """PeerGNN with optional, independent SupCon and meter-observation experiments."""

    def __init__(
        self, *, pair_mode: str = "off", supcon_weight: float = 0.0, temperature: float = 0.1,
        meters: str = "full", **kwargs,
    ) -> None:
        if pair_mode not in {"off", "same", "cross"} or meters not in {"full", "pooled", "attention", "hops"}:
            raise ValueError("unknown pairing or meter mode")
        if temperature <= 0 or supcon_weight < 0 or (supcon_weight and pair_mode == "off"):
            raise ValueError("SupCon requires a positive temperature and an active pairing mode")
        super().__init__(sparse_observations=meters != "full", **kwargs)
        self.pair_mode = pair_mode
        self.supcon_weight = supcon_weight
        self.temperature = temperature
        self.meter_mode = meters
        d = self.hidden_dim
        self.projection = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)) if supcon_weight else None
        self.meter_attention = (
            MeterAttention(d, self.heads, hop_bias=meters == "hops") if meters in {"attention", "hops"} else None
        )

    def _meter_info(self, x: torch.Tensor, edge_index: torch.Tensor) -> dict[str, torch.Tensor]:
        info = self._graph_info(x, edge_index)
        if "observed" not in info:
            node_types = x[0, :, TYPE_CHANNEL].detach().cpu().numpy().round().astype(np.int64)
            meters, hops = meter_layout(node_types, edge_index.detach().cpu().numpy())
            observed = np.zeros(len(node_types), dtype=bool)
            observed[meters] = True
            info["observed"] = torch.as_tensor(observed, device=x.device)
            info["meters"] = torch.as_tensor(meters, device=x.device)
            info["meter_hops"] = torch.as_tensor(hops, dtype=x.dtype, device=x.device)
        return info

    def _hidden(
        self, x: torch.Tensor, edge_index: torch.Tensor, *, info: dict[str, torch.Tensor] | None = None,
        extra_embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.meter_mode == "full":
            return super()._hidden(x, edge_index, info=info, extra_embedding=extra_embedding)
        info = self._meter_info(x, edge_index)
        h, types = super()._hidden(x, edge_index, observed=info["observed"], info=info)
        if self.meter_attention is not None:
            h = self.meter_attention(h, info["meters"], info["meter_hops"])
        return h, types

    @property
    def has_training_loss(self) -> bool:
        return self.projection is not None or super().has_training_loss

    def training_loss(
        self, features: torch.Tensor, edge_index: torch.Tensor, targets: torch.Tensor, feeder: str,
        criterion: nn.Module, *, fault_types: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.projection is None:
            return super().training_loss(features, edge_index, targets, feeder, criterion)
        if self.pair_mode == "cross" and fault_types is None:
            raise ValueError("cross-type SupCon requires fault types")
        x = features.unsqueeze(0) if features.ndim == 2 else features
        x = self.augment_measurement_noise(self.augment_scale(x), feeder)
        h, node_types = self._hidden(x, edge_index)
        ce = criterion(self.readout(h).squeeze(-1), targets)
        embedding = self.projection(h[torch.arange(len(targets), device=targets.device), targets])
        loss = ce + self.supcon_weight * supervised_contrastive_loss(
            embedding, targets, fault_types, temperature=self.temperature,
        )
        if self.align_weight:
            loss = loss + self.align_weight * self.alignment_loss(h, node_types, feeder)
        return loss, ce
