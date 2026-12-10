"""Candidate-specific regression of observed voltage changes on shared source paths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from models.proposed.sweep_gnn import build_rooted_tree


@dataclass
class SharedPaths:
    preorder: torch.Tensor
    inverse: torch.Tensor
    stop: torch.Tensor
    tour_nodes: torch.Tensor
    signs: torch.Tensor
    enter: torch.Tensor
    ss_kernel: torch.Tensor
    permutation: torch.Tensor

    @classmethod
    def build(cls, edges, types):
        device = edges.device
        sources = np.flatnonzero(types.detach().cpu().numpy() == 4)
        root = int(sources[0]) if len(sources) else 0
        n = len(types)
        tree = build_rooted_tree(edges.detach().cpu().numpy(), n, root)
        children = [[] for _ in range(n)]
        for level, parent_indices in enumerate(tree.parent_local[1:], start=1):
            for u, p in zip(tree.levels[level], tree.levels[level-1][parent_indices]):
                children[p].append(int(u))
        order, nodes, signs = [], [], []
        enter, stop = np.empty(n, int), np.empty(n, int)
        stack = [(root, True)]
        while stack:
            u, opening = stack.pop()
            if opening:
                enter[u] = len(nodes)
                order.append(u)
                stack.append((u, False))
                stack.extend((v, True) for v in reversed(sorted(children[u])))
            else:
                stop[u] = len(order)
            nodes.append(u)
            signs.append(1 if opening else -1)
        inverse = np.argsort(order)
        size = stop - inverse
        size[root] = 0
        # Along the path to v, adding an edge at depth d increments k² by
        # 2d-1 on precisely its downstream subtree.
        def path_sum(values):
            return np.cumsum(values[nodes] * signs, dtype=np.float64)[enter]
        total = path_sum(size)
        ss = np.maximum(path_sum((2 * tree.depth.astype(np.int64) - 1) * size) - total**2/n, 0)
        permutation = np.random.default_rng(2026).permutation(n)
        return cls(*(torch.as_tensor(a, device=device) for a in
                     (order, inverse, stop, nodes, signs, enter, ss, permutation)))

    def fit(self, sag, permute=False):
        y = sag.double()
        if permute:
            y = y[:, self.permutation]
        y = y - y.mean(dim=1, keepdim=True)
        pref = nn.functional.pad(y[:, self.preorder].cumsum(1), (1, 0))
        sub = pref[:, self.stop] - pref[:, self.inverse]
        # The root contributes no edge. Subtract its accumulated roundoff.
        cov = (sub[:, self.tour_nodes] * self.signs).cumsum(1)[:, self.enter] - sub[:, self.preorder[:1]]
        ss_y = y.square().sum(1, keepdim=True)
        valid = (self.ss_kernel > 0) & (ss_y > 0)
        slope = torch.where(valid, cov / self.ss_kernel.clamp_min(1e-30), 0.)
        r2 = torch.where(valid, slope * cov / ss_y.clamp_min(1e-30), 0.).clamp(0, 1)
        return torch.stack((r2, slope), dim=-1).to(sag.dtype)


class PeerPathFit(nn.Module):
    """The legacy model is composed, so its checkpoint format remains independent."""

    has_training_loss = True

    def __init__(self, peer, arm, pair_mode="off"):
        super().__init__()
        if arm not in ("fit_only", "raw_gate", "fixed", "gate"):
            raise ValueError(f"Unknown path-fit arm {arm}")
        self.peer, self.arm, self.pair_mode = peer, arm, pair_mode
        self.type_embedding = nn.Embedding(13, 4) if arm == "raw_gate" else None
        width = 28 if arm == "raw_gate" else 2
        hidden = 8 if arm == "raw_gate" else 48
        self.aux = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.gate = nn.Linear(10, 1) if arm in ("gate", "raw_gate") else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        if arm == "fit_only":
            self.peer.requires_grad_(False)
        self._tree = None
        self._cache_key = None
        self.permute = False

    def components(self, x, edges):
        types = x[0, :, 8].round().long()
        if self.arm == "raw_gate":
            src, dst = edges
            degree = 1 + torch.bincount(dst, minlength=x.shape[1]).view(1, -1, 1)
            signals = x[..., :8]
            first = signals.index_add(1, dst, signals[:, src]) / degree
            second = first.index_add(1, dst, first[:, src]) / degree
            emb = self.type_embedding(types).expand(x.shape[0], -1, -1)
            features = torch.cat((signals, first, second, emb), dim=-1)
            gate_info = torch.stack((first[..., 2]-signals[..., 2], second[..., 2]-first[..., 2]), -1)
        else:
            # The harness may reuse identical topology across different tensors.
            # Include source identity; node types are fixed within a feeder batch.
            info = self.peer._graph_info(x, edges)
            source = (types == 4).nonzero().flatten()
            key = (id(info), int(source[0]) if len(source) else 0)
            if key != self._cache_key:
                self._tree = SharedPaths.build(edges, types)
                self._cache_key = key
            features = self._tree.fit(x[..., 6]-x[..., 2], self.permute)
            gate_info = features
        auxiliary = self.aux(features).squeeze(-1)
        auxiliary = auxiliary - auxiliary.mean(1, keepdim=True)
        if self.arm == "fit_only":
            return auxiliary, None, auxiliary, None
        local = self.peer.encode(x, edges)
        local = local - local.mean(1, keepdim=True)
        weight = (self.gate(torch.cat((x[..., :8], gate_info), -1)).squeeze(-1).sigmoid()
                  if self.gate is not None else torch.full_like(local, 0.5))
        return torch.lerp(local, auxiliary, weight), local, auxiliary, weight

    def encode(self, x, edges):
        if x.ndim == 2:
            return self.components(x.unsqueeze(0), edges)[0][0]
        return self.components(x, edges)[0]

    def forward(self, graph):
        return self.encode(graph.x, graph.edge_index)

    def training_loss(self, features, edges, targets, feeder, criterion):
        x = self.peer.augment_measurement_noise(features, feeder)
        loss = criterion(self.encode(x, edges), targets)
        return loss, loss
