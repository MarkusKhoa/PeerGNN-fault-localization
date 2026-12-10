"""Score each potential fault location from the two sides of every feeder edge."""

from dataclasses import dataclass
import hashlib

import numpy as np
import torch
from torch import nn

from data.measurement_noise import augment_measurements
from models.proposed.contrast_gnn import scenario_rank
from models.proposed.sweep_gnn import build_rooted_tree


@dataclass
class TreeCuts:
    order: torch.Tensor
    inverse: torch.Tensor
    parent: torch.Tensor
    end: torch.Tensor
    size: torch.Tensor

    @classmethod
    def build(cls, edges, n, device):
        tree = build_rooted_tree(edges, n, root=0)
        children = [[] for _ in range(n)]
        parent = np.zeros(n, dtype=np.int64)
        size = np.ones(n, dtype=np.int64)
        for depth in range(1, len(tree.levels)):
            nodes = tree.levels[depth]
            parent[nodes] = tree.levels[depth - 1][tree.parent_local[depth]]
            size[nodes] = tree.subtree_size[depth]
            for v in nodes:
                children[parent[v]].append(v)
        # Each child-side component occupies one contiguous DFS interval.
        order = []
        stack = [tree.root]
        while stack:
            u = stack.pop()
            order.append(u)
            stack.extend(children[u])
        order = np.asarray(order)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(n)
        size = size[order[1:]]
        end = np.arange(1, n) + size
        arrays = (order, inverse, parent[order[1:]], end, size)
        return cls(*(torch.as_tensor(a, device=device) for a in arrays))

    def side_inputs(self, x):
        """Per electrical group, pair each endpoint's pre/post values with its side's mean rank."""
        pre, post = x[..., 4:8], x[..., :4]
        ranks = scenario_rank((post - pre).abs())[:, self.order]
        cumulative = ranks.cumsum(1, dtype=torch.float64)
        inside = cumulative[:, self.end - 1] - cumulative[:, :-1]
        child_mean = (inside / self.size[:, None]).to(x.dtype)
        parent_mean = ((cumulative[:, -1:] - inside) / (x.size(1) - self.size[:, None])).to(x.dtype)
        child = self.order[1:]
        left = torch.stack((pre[:, self.parent], post[:, self.parent], parent_mean), dim=-1)
        right = torch.stack((pre[:, child], post[:, child], child_mean), dim=-1)
        return left, right

    def integrate(self, evidence):
        """Root score is -sum(a). Every candidate in a child interval gains 2a."""
        batch, edges, groups = evidence.shape
        a = evidence.double()
        changes = a.new_zeros(batch, edges + 2, groups)
        changes[:, 1:-1] = 2 * a
        changes = changes.index_add(1, self.end, -2 * a)
        scores = changes[:, :-1].cumsum(1) - a.sum(dim=1, keepdim=True)
        return scores[:, self.inverse].to(evidence.dtype)


class EdgeCutScorer(nn.Module):
    def __init__(self, hidden_dim, trim, noise_rms=None, noise_seed=0):
        super().__init__()
        self.trim = trim
        self.functions = nn.ModuleList(
            nn.Sequential(nn.Linear(6, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1, bias=False))
            for _ in range(4)
        )
        self.noise_rms = noise_rms
        self.noise_seed = noise_seed
        self.has_training_loss = noise_rms is not None
        self._generator = None
        self._trees = {}

    def encode(self, features, edge_index):
        x = features.unsqueeze(0) if features.ndim == 2 else features
        edges = edge_index.detach().cpu().contiguous().numpy()
        key = (x.size(1), x.device, hashlib.sha1(edges.tobytes()).digest())
        if key not in self._trees:
            self._trees[key] = TreeCuts.build(edges, x.size(1), x.device)
        tree = self._trees[key]
        left, right = tree.side_inputs(x)
        lr = torch.cat((left, right), dim=-1)
        rl = torch.cat((right, left), dim=-1)
        evidence = torch.cat([
            fn(lr[:, :, group]) - fn(rl[:, :, group]) for group, fn in enumerate(self.functions)
        ], dim=-1)
        by_group = tree.integrate(evidence)
        logits = by_group.sum(dim=-1)
        if self.trim:
            logits = logits - by_group.amax(dim=-1)
        return logits.squeeze(0) if features.ndim == 2 else logits

    def training_loss(self, features, edge_index, targets, feeder, criterion):
        if self._generator is None or self._generator.device != features.device:
            self._generator = torch.Generator(device=features.device).manual_seed(self.noise_seed)
        x = augment_measurements(features, self.noise_rms[feeder], self._generator)
        loss = criterion(self.encode(x, edge_index), targets)
        return loss, loss

    def forward(self, graph):
        return self.encode(graph.x, graph.edge_index)
