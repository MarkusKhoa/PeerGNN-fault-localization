"""SweepGnn: a type-conditioned backward/forward sweep network for radial feeders.

A radial distribution feeder is a tree rooted at the substation. The classic radial
power-flow solver sweeps the tree twice: leaves to root (backward) and root to leaves
(forward). This model borrows that schedule instead of running T synchronous
message-passing steps:

* Backward sweep (leaves to root): every node summarises its subtree. Children send
  messages transformed by their equipment type; the parent pools them with max and
  mean (max keeps the peak anomaly), then updates with a gated cell.
* Forward sweep (root to leaves): every node receives the context of the path from the
  substation, transformed by its parent's equipment type, together with its own subtree
  summary.
* Readout: an MLP over [subtree summary, path context, type embedding, depth encoding]
  gives one logit per node.

Two sweeps cover any depth, so there is no T and the receptive field is the whole tree.
The parameter count does not depend on feeder size or depth. Equipment type enters as a
learned embedding (never as a number) and as low-rank per-type message transforms.

Switches for ablation: ``typed``, ``pool``, ``sweeps``, ``shuffle_types``.

``direct`` (v2, off by default) adds three ungated channels to the readout: the maximum and the mean over
the subtree below a node, and the mean along the path from the root. They play the role of the sums of the
radial power-flow sweeps (currents summed up the tree, voltage drops summed down it). The gated sweeps
attenuate a far-away anomaly exponentially with the hop distance; these channels do not, because a max or a
sum passes its gradient to every contributing node unchanged.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data

TYPE_CHANNEL = 8
SOURCE_TYPE = 4
POOLS = ("maxmean", "mean")
SWEEPS = ("both", "up", "down")
DEPTH_ENC_DIM = 8


@dataclass
class RootedTree:
    """A feeder as a rooted tree, grouped by depth. CPU copy plus per-device views."""

    root: int
    n_nodes: int
    levels: list[np.ndarray]  # node indices at each depth, ascending
    parent_local: list[np.ndarray]  # for depth >= 1: position of each node's parent in levels[depth - 1]
    depth: np.ndarray  # [N] depth of each node
    order: np.ndarray  # concatenation of levels
    inverse: np.ndarray  # argsort(order): maps level order back to node order
    has_child: list[np.ndarray]  # for each depth: bool mask over levels[depth]
    child_count: list[np.ndarray]  # for depth >= 1: children per node of levels[depth - 1]
    shuffled_types: np.ndarray | None = None
    subtree_size: list[np.ndarray] | None = None  # nodes in the subtree of each node, per depth
    _device_views: dict = field(default_factory=dict)

    @property
    def max_depth(self) -> int:
        return len(self.levels) - 1

    def on(self, device: torch.device) -> dict:
        """Index tensors on ``device`` (built once per device)."""

        key = str(device)
        if key not in self._device_views:
            self._device_views[key] = {
                "levels": [torch.as_tensor(a, dtype=torch.long, device=device) for a in self.levels],
                "parent_local": [torch.as_tensor(a, dtype=torch.long, device=device) for a in self.parent_local],
                "order": torch.as_tensor(self.order, dtype=torch.long, device=device),
                "inverse": torch.as_tensor(self.inverse, dtype=torch.long, device=device),
                "has_child": [torch.as_tensor(a, dtype=torch.bool, device=device) for a in self.has_child],
                "child_count": [
                    torch.as_tensor(np.maximum(a, 1), dtype=torch.float32, device=device) for a in self.child_count
                ],
                "depth": torch.as_tensor(self.depth, dtype=torch.float32, device=device),
                "subtree_size": None
                if self.subtree_size is None
                else [torch.as_tensor(a, dtype=torch.float32, device=device) for a in self.subtree_size],
                "shuffled_types": None
                if self.shuffled_types is None
                else torch.as_tensor(self.shuffled_types, dtype=torch.long, device=device),
            }
        return self._device_views[key]


def build_rooted_tree(edge_index: np.ndarray, n_nodes: int, root: int) -> RootedTree:
    """BFS tree from ``root``. Raises unless the undirected graph is a tree."""

    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"edge_index must be [2, E], got {edge_index.shape}")
    pairs = {(int(min(a, b)), int(max(a, b))) for a, b in edge_index.T.tolist() if a != b}
    if len(pairs) != n_nodes - 1:
        raise ValueError(f"feeder is not a tree: {len(pairs)} undirected edges for {n_nodes} nodes")
    neighbours: list[list[int]] = [[] for _ in range(n_nodes)]
    for a, b in pairs:
        neighbours[a].append(b)
        neighbours[b].append(a)
    depth = np.full(n_nodes, -1, dtype=np.int64)
    parent = np.full(n_nodes, -1, dtype=np.int64)
    depth[root] = 0
    queue: deque[int] = deque([root])
    while queue:
        node = queue.popleft()
        for other in neighbours[node]:
            if depth[other] < 0:
                depth[other] = depth[node] + 1
                parent[other] = node
                queue.append(other)
    if (depth < 0).any():
        raise ValueError("feeder is not connected")
    max_depth = int(depth.max())
    levels = [np.flatnonzero(depth == d).astype(np.int64) for d in range(max_depth + 1)]
    position = np.zeros(n_nodes, dtype=np.int64)
    for nodes in levels:
        position[nodes] = np.arange(len(nodes))
    parent_local = [np.zeros(0, dtype=np.int64)] + [position[parent[levels[d]]] for d in range(1, max_depth + 1)]
    child_count: list[np.ndarray] = [np.zeros(0, dtype=np.int64)]
    has_child: list[np.ndarray] = []
    for d in range(max_depth + 1):
        if d < max_depth:
            counts = np.bincount(parent_local[d + 1], minlength=len(levels[d]))
        else:
            counts = np.zeros(len(levels[d]), dtype=np.int64)
        has_child.append(counts > 0)
        if d < max_depth:
            child_count.append(counts)
    order = np.concatenate(levels)
    inverse = np.argsort(order)
    sizes = [np.ones(len(nodes), dtype=np.int64) for nodes in levels]
    for d in range(max_depth, 0, -1):
        np.add.at(sizes[d - 1], parent_local[d], sizes[d])
    return RootedTree(
        root=root,
        n_nodes=n_nodes,
        levels=levels,
        parent_local=parent_local,
        depth=depth,
        order=order,
        inverse=inverse,
        has_child=has_child,
        child_count=child_count,
        subtree_size=sizes,
    )


def depth_encoding(depth: torch.Tensor, dim: int = DEPTH_ENC_DIM) -> torch.Tensor:
    """Parameter-free sinusoidal encoding of depth, [N] -> [N, dim]."""

    freqs = torch.exp(torch.arange(dim // 2, device=depth.device, dtype=torch.float32) * (-math.log(64.0) / (dim // 2)))
    angles = depth.unsqueeze(-1) * freqs
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)


class SweepGnn(nn.Module):
    """Type-conditioned backward/forward sweep network. See module docstring."""

    def __init__(
        self,
        in_channels: int = 9,
        hidden_dim: int = 20,
        dropout: float = 0.0,
        n_types: int = 11,
        rank: int = 2,
        typed: bool = True,
        pool: str = "maxmean",
        sweeps: str = "both",
        shuffle_types: bool = False,
        shuffle_seed: int = 0,
        direct: bool = False,
        direct_dim: int = 8,
    ) -> None:
        super().__init__()
        if in_channels <= TYPE_CHANNEL:
            raise ValueError(f"in_channels must include the type channel (index {TYPE_CHANNEL})")
        if hidden_dim < 1 or rank < 1 or n_types < 1:
            raise ValueError("hidden_dim, rank and n_types must be >= 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}")
        if sweeps not in SWEEPS:
            raise ValueError(f"sweeps must be one of {SWEEPS}")
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.n_types = n_types
        self.rank = rank
        self.typed = typed
        self.pool = pool
        self.sweeps = sweeps
        self.shuffle_types = shuffle_types
        self.shuffle_seed = shuffle_seed
        if direct_dim < 1:
            raise ValueError("direct_dim must be >= 1")
        self.direct = direct
        self.direct_dim = direct_dim
        d = hidden_dim
        # Typed models see only the electrical channels as numbers; the type goes through an embedding.
        # The untyped control keeps the raw type code as one more number, like the GGNN baseline.
        self.input_proj = nn.Linear(in_channels - 1 if typed else in_channels, d)
        self.type_emb = nn.Embedding(n_types, d) if typed else None
        self.up_message = nn.Linear(d, d)
        self.down_message = nn.Linear(d, d)
        if typed:
            self.up_v = nn.Parameter(torch.empty(n_types, d, rank))
            self.up_u = nn.Parameter(torch.zeros(n_types, d, rank))
            self.down_v = nn.Parameter(torch.empty(n_types, d, rank))
            self.down_u = nn.Parameter(torch.zeros(n_types, d, rank))
        self.up_cell = nn.GRUCell((2 if pool == "maxmean" else 1) * d, d)
        self.root_proj = nn.Linear(d, d)
        self.down_cell = nn.GRUCell(d, d)
        parts = {"both": 2, "up": 1, "down": 1}[sweeps]
        readout_in = parts * d + (d if typed else 0) + DEPTH_ENC_DIM + (3 * direct_dim if direct else 0)
        self.readout_hidden = nn.Linear(readout_in, d)
        self.readout_out = nn.Linear(d, 1)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self._trees: dict[tuple[int, int, str], RootedTree] = {}
        self._reset_parameters()
        if direct:
            # Built after _reset_parameters so direct=False draws exactly the same random numbers as before.
            self.peak_proj = nn.Linear(d, direct_dim)
            self.mean_proj = nn.Linear(d, direct_dim)
            self.path_proj = nn.Linear(d, direct_dim)
            for module in (self.peak_proj, self.mean_proj, self.path_proj):
                nn.init.kaiming_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def _reset_parameters(self) -> None:
        for module in (self.input_proj, self.up_message, self.down_message, self.root_proj, self.readout_hidden):
            nn.init.kaiming_normal_(module.weight)
            nn.init.zeros_(module.bias)
        nn.init.xavier_normal_(self.readout_out.weight)
        nn.init.zeros_(self.readout_out.bias)
        if self.typed:
            nn.init.normal_(self.type_emb.weight, std=0.1)
            nn.init.normal_(self.up_v, std=1.0 / math.sqrt(self.hidden_dim))
            nn.init.normal_(self.down_v, std=1.0 / math.sqrt(self.hidden_dim))

    # ------------------------------------------------------------------ tree

    def _tree_for(self, features: torch.Tensor, edge_index: torch.Tensor) -> RootedTree:
        """Rooted tree of this feeder, built once and cached by the content of edge_index."""

        n_nodes = int(features.shape[1])
        edges_cpu = edge_index.detach().cpu().numpy()
        digest = hashlib.sha1(np.ascontiguousarray(edges_cpu).tobytes()).hexdigest()
        key = (n_nodes, int(edges_cpu.shape[1]), digest)
        tree = self._trees.get(key)
        if tree is not None:
            return tree
        types = features[0, :, TYPE_CHANNEL].detach().cpu().numpy().round().astype(np.int64)
        sources = np.flatnonzero(types == SOURCE_TYPE)
        root = int(sources[0]) if sources.size else 0
        tree = build_rooted_tree(edges_cpu, n_nodes, root)
        if self.shuffle_types:
            rng = np.random.default_rng(self.shuffle_seed)
            tree.shuffled_types = rng.permutation(np.clip(types, 0, self.n_types - 1))
        self._trees[key] = tree
        return tree

    # ------------------------------------------------------------- messages

    def _typed_message(
        self,
        h: torch.Tensor,
        base: nn.Linear,
        v: torch.Tensor | None,
        u: torch.Tensor | None,
        types: torch.Tensor,
    ) -> torch.Tensor:
        """ReLU(W h + low-rank per-type correction). ``types`` holds the sender type of each row of ``h``."""

        out = base(h)
        if self.typed:
            v_n = v[types]  # [L, d, r]
            u_n = u[types]
            low = torch.einsum("bld,ldr->blr", h, v_n)
            out = out + torch.einsum("blr,ldr->bld", low, u_n)
        return F.relu(out)

    def _direct_channels(
        self, h0_levels: list[torch.Tensor], tree: RootedTree, view: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Peak and mean of the subtree below each node, and the mean along the path from the root.

        Each is a plain max or sum over the tree (the radial power-flow sums), with no gate between a node
        and the readout of any other node, so the gradient does not shrink with the hop distance.
        Returns three [batch, nodes, direct_dim] tensors in node order.
        """

        levels = view["levels"]
        batch = h0_levels[0].shape[0]
        k = self.direct_dim
        peak_src = [self.peak_proj(h) for h in h0_levels]
        sum_src = [self.mean_proj(h) for h in h0_levels]
        path_src = [self.path_proj(h) for h in h0_levels]
        peak = list(peak_src)
        total = list(sum_src)
        for depth in range(tree.max_depth, 0, -1):
            parent_local = view["parent_local"][depth]
            n_parents = len(levels[depth - 1])
            index = parent_local.view(1, -1, 1).expand(batch, -1, k)
            best = peak[depth].new_zeros(batch, n_parents, k).scatter_reduce(
                1, index, peak[depth], reduce="amax", include_self=False
            )
            mask = view["has_child"][depth - 1].view(1, -1, 1)
            peak[depth - 1] = torch.where(mask, torch.maximum(peak[depth - 1], best), peak[depth - 1])
            total[depth - 1] = total[depth - 1].index_add(1, parent_local, total[depth])
        subtree_mean = [t / s.view(1, -1, 1) for t, s in zip(total, view["subtree_size"])]
        prefix = [path_src[0]]
        for depth in range(1, tree.max_depth + 1):
            prefix.append(prefix[depth - 1][:, view["parent_local"][depth]] + path_src[depth])
        path_mean = [p / (depth + 1.0) for depth, p in enumerate(prefix)]
        inverse = view["inverse"]
        return tuple(torch.cat(chan, dim=1)[:, inverse] for chan in (peak, subtree_mean, path_mean))  # type: ignore[return-value]

    # -------------------------------------------------------------- forward

    def encode(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Logits. ``features`` is [nodes, channels] or [batch, nodes, channels]."""

        if features.dim() == 2:
            x = features.unsqueeze(0)
            squeeze = True
        elif features.dim() == 3:
            x = features
            squeeze = False
        else:
            raise ValueError(f"features must be 2-D or 3-D, got {tuple(features.shape)}")
        if x.shape[-1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} channels, got {x.shape[-1]}")
        batch, n_nodes, _ = x.shape
        d = self.hidden_dim
        tree = self._tree_for(x, edge_index)
        view = tree.on(x.device)
        levels = view["levels"]

        node_type = x[0, :, TYPE_CHANNEL].round().long().clamp(0, self.n_types - 1)
        if view["shuffled_types"] is not None:
            node_type = view["shuffled_types"]
        if self.typed:
            h0 = F.relu(self.input_proj(x[..., :TYPE_CHANNEL]) + self.type_emb(node_type).unsqueeze(0))
        else:
            h0 = F.relu(self.input_proj(x))
        h0_levels = [h0[:, nodes] for nodes in levels]
        up = list(h0_levels)

        # Backward sweep: leaves to root.
        if self.sweeps in ("both", "up"):
            for depth in range(tree.max_depth, 0, -1):
                child_nodes = levels[depth]
                message = self._typed_message(
                    up[depth], self.up_message, getattr(self, "up_v", None), getattr(self, "up_u", None),
                    node_type[child_nodes],
                )
                parent_local = view["parent_local"][depth]
                n_parents = len(levels[depth - 1])
                mean = message.new_zeros(batch, n_parents, d).index_add(1, parent_local, message)
                mean = mean / view["child_count"][depth].view(1, -1, 1)
                if self.pool == "maxmean":
                    index = parent_local.view(1, -1, 1).expand(batch, -1, d)
                    peak = message.new_zeros(batch, n_parents, d).scatter_reduce(
                        1, index, message, reduce="amax", include_self=False
                    )
                    pooled = torch.cat((peak, mean), dim=-1)
                else:
                    pooled = mean
                updated = self.up_cell(
                    pooled.reshape(-1, pooled.shape[-1]), up[depth - 1].reshape(-1, d)
                ).view(batch, n_parents, d)
                mask = view["has_child"][depth - 1].view(1, -1, 1)
                up[depth - 1] = torch.where(mask, updated, up[depth - 1])

        # Forward sweep: root to leaves.
        down: list[torch.Tensor] = []
        if self.sweeps in ("both", "down"):
            seed = up if self.sweeps == "both" else h0_levels
            down.append(F.relu(self.root_proj(seed[0])))
            for depth in range(1, tree.max_depth + 1):
                parent_local = view["parent_local"][depth]
                parent_nodes = levels[depth - 1][parent_local]
                parent_state = down[depth - 1][:, parent_local]
                message = self._typed_message(
                    parent_state, self.down_message, getattr(self, "down_v", None), getattr(self, "down_u", None),
                    node_type[parent_nodes],
                )
                n_here = len(levels[depth])
                down.append(
                    self.down_cell(message.reshape(-1, d), seed[depth].reshape(-1, d)).view(batch, n_here, d)
                )

        # Direct channels: ungated sums and maxima along the tree, so a far-away anomaly reaches the
        # readout without passing through a chain of gates.
        direct_parts: list[torch.Tensor] = []
        if self.direct:
            peak, subtree_mean, path_mean = self._direct_channels(h0_levels, tree, view)
            direct_parts = [peak, subtree_mean, path_mean]

        # Readout in node order.
        inverse = view["inverse"]
        parts: list[torch.Tensor] = []
        if self.sweeps in ("both", "up"):
            parts.append(torch.cat(up, dim=1)[:, inverse])
        if self.sweeps in ("both", "down"):
            parts.append(torch.cat(down, dim=1)[:, inverse])
        if self.typed:
            parts.append(self.type_emb(node_type).unsqueeze(0).expand(batch, -1, -1))
        parts.append(depth_encoding(view["depth"]).unsqueeze(0).expand(batch, -1, -1))
        parts.extend(direct_parts)
        hidden = F.relu(self.readout_hidden(torch.cat(parts, dim=-1)))
        logits = self.readout_out(self.dropout(hidden)).squeeze(-1)
        return logits.squeeze(0) if squeeze else logits

    def forward(self, graph: Data) -> torch.Tensor:
        """Logits [n_nodes] for one graph, or [batch, n_nodes] if x is 3-D."""

        return self.encode(graph.x, graph.edge_index)

    def score(self, graph: Data) -> torch.Tensor:
        """NodeScorer adapter for a single scenario graph."""

        was_training = self.training
        self.eval()
        with torch.no_grad():
            logits = self.encode(graph.x, graph.edge_index)
        if was_training:
            self.train()
        if logits.dim() != 1:
            raise ValueError(f"score() expects one graph, got logits {tuple(logits.shape)}")
        return logits
