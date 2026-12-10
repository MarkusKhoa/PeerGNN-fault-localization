"""Input-dependent inference for trained PeerGNN fault localizers on released sensor channels."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn.functional import one_hot

from models.proposed.contrast_gnn import ContrastGnn, contrast_quantities
from models.proposed.peer_snapshot_denoise import denoise_snapshot, has_estimable_tail


class PeerNoiseInference(nn.Module):
    """Wrap a fitted backbone; a batch contains snapshots of the same feeder graph."""

    def __init__(self, backbone: ContrastGnn):
        super().__init__()
        self.backbone = backbone
        uniform = torch.quasirandom.SobolEngine(8, scramble=True, seed=105).draw(16)
        normal = 2**0.5 * torch.erfinv(2 * uniform - 1)
        directions = torch.cat([normal, -normal]).to(next(backbone.parameters()))
        self.register_buffer("directions", directions, persistent=False)
        self.eval()

    def _expected_type_z(self, x: torch.Tensor) -> torch.Tensor:
        values = x[..., :8]
        sigma = 0.01 * values.square().mean(dim=1, keepdim=True).sqrt()
        groups = x[0, :, 8].round().long().clamp(0, self.backbone.n_types - 1)
        if not self.backbone.typed:
            groups = torch.zeros_like(groups)
        membership = one_hot(groups, self.backbone.n_types).to(x)
        count = membership.sum(0)
        denominator = count.clamp_min(1)[None, :, None]
        anchor = (torch.einsum("bnc,ng->bgc", contrast_quantities(x), membership) / denominator)[:, groups]
        total = torch.zeros_like(values)
        squared = torch.zeros_like(total)
        # Bound each [directions, batch, nodes, channels] working tensor for larger batches.
        bytes_per_direction = max(values.numel() * values.element_size(), 1)
        directions_per_chunk = max(1, min(len(self.directions), (8 * 1024**2) // bytes_per_direction))
        for directions in self.directions.split(directions_per_chunk):
            perturbed = values + sigma * directions[:, None, None, :]
            centered = contrast_quantities(perturbed) - anchor
            total += centered.sum(dim=0)
            squared += centered.square().sum(dim=0)
        mean = total / len(self.directions)
        second = squared / len(self.directions)
        center = torch.einsum("bnc,ng->bgc", mean, membership) / denominator
        group_second = torch.einsum("bnc,ng->bgc", second, membership) / denominator
        variance = (group_second - center.square()).clamp_min(0)
        z = (mean - center[:, groups]) / (variance[:, groups].sqrt() + 1e-6)
        return z.clamp(-10, 10).masked_fill((count[groups] < 2)[None, :, None], 0)

    @torch.inference_mode()
    def encode_clean(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """Evaluate the moment-corrected branch for a batch of clean snapshots."""
        return self.backbone.encode(x, edges, type_z=self._expected_type_z(x))

    @torch.inference_mode()
    def encode(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        single = features.ndim == 2
        x = features.unsqueeze(0) if single else features
        if x.ndim != 3 or x.shape[-1] != 9:
            raise ValueError("Expected [nodes, 9] or [batch, nodes, 9] sensor features")
        raw = x.cpu().numpy()
        noisy = has_estimable_tail(raw)
        scores = x.new_empty(x.shape[:2])
        if noisy.any():
            indices = torch.as_tensor(np.flatnonzero(noisy), device=x.device)
            restored = np.stack([denoise_snapshot(event) for event in raw[noisy]])
            scores[indices] = self.backbone.encode(torch.from_numpy(restored).to(x), edge_index)
        if not noisy.all():
            indices = torch.as_tensor(np.flatnonzero(~noisy), device=x.device)
            scores[indices] = self.encode_clean(x[indices], edge_index)
        return scores.squeeze(0) if single else scores

    def forward(self, graph) -> torch.Tensor:
        return self.encode(graph.x, graph.edge_index)
