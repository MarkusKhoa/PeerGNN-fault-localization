"""Additional fault-localization features from the released PeerGNN channels."""

from __future__ import annotations

import torch
from torch import nn

from models.proposed.contrast_gnn import neighbour_max, scenario_rank
from models.proposed.peer_study import PeerStudyGnn
from models.proposed.sweep_gnn import DEPTH_ENC_DIM, depth_encoding


FEATURE_WIDTHS = {"local_peak": 1, "mean": 2, "depth": DEPTH_ENC_DIM, "joint": 1, "wide": 1}


def fault_features(
    x: torch.Tensor, info: dict[str, torch.Tensor], features: tuple[str, ...],
) -> torch.Tensor:
    """Return [batch, nodes, feature] using the bidirectional feeder edges."""
    sag = x[..., 6:7] - x[..., 2:3]
    src, dst = info["src"], info["dst"]
    quantities = {}
    if "local_peak" in features:
        quantities["local_peak"] = scenario_rank(sag - neighbour_max(sag, src, dst))
    if "mean" in features or "wide" in features:
        if "degree_with_self" not in info:
            info["degree_with_self"] = 1 + torch.bincount(dst, minlength=x.shape[1]).view(1, -1, 1)
        degree = info["degree_with_self"]
        smoothed = sag
        for hop in range(1, 5 if "wide" in features else 3):
            smoothed = smoothed.index_add(1, dst, smoothed[:, src]) / degree
            if hop == 1:
                first = smoothed
            if hop == 2 and "mean" in features:
                quantities["mean"] = scenario_rank(torch.cat((first, smoothed), dim=-1))
        if "wide" in features:
            feeder_mean = sag.mean(dim=1, keepdim=True)
            scale = (sag - feeder_mean).abs().amax(dim=1, keepdim=True)
            quantities["wide"] = (smoothed - feeder_mean) / (scale + 1e-6)
    if "joint" in features:
        angle_change = (x[..., 3:4] - x[..., 7:8]).abs()
        ranks = scenario_rank(torch.cat((sag, angle_change), dim=-1))
        quantities["joint"] = ranks.prod(dim=-1, keepdim=True)
    if "depth" in features:
        quantities["depth"] = depth_encoding(info["depth"]).to(x).unsqueeze(0).expand(x.shape[0], -1, -1)
    return torch.cat([quantities[name] for name in features], dim=-1)


class PeerFaultFeaturesGnn(PeerStudyGnn):
    """Gaussian PeerGNN with an optional bias-free projection of additional features."""

    def __init__(self, *, fault_feature_names: tuple[str, ...] = (), **kwargs) -> None:
        super().__init__(**kwargs)
        self.fault_feature_names = fault_feature_names
        if fault_feature_names and (self.meter_mode != "full" or self.angle_mode != "full" or self.use_depth):
            raise ValueError("Fault feature ablations require full inputs and the no-depth backbone")
        width = sum(FEATURE_WIDTHS[name] for name in fault_feature_names)
        self.fault_projection = nn.Linear(width, self.hidden_dim, bias=False) if width else None
        if self.fault_projection is not None:
            nn.init.zeros_(self.fault_projection.weight)

    def _hidden(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fault_projection is None:
            return super()._hidden(x, edge_index)
        info = self._graph_info(x, edge_index)
        extra = self.fault_projection(fault_features(x, info, self.fault_feature_names))
        return super()._hidden(x, edge_index, info=info, extra_embedding=extra)
