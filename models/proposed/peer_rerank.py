"""PeerRerank: shortlist with PeerGNN (ContrastGnn), then compare the shortlisted nodes with each other.

Why (evidence from the P4REST runs):
- Every model in the benchmark (GGNN, GCN, GAT, SAGE, Deep GCN, RF and ContrastGnn) scores each node on its own and
  takes a softmax. None of them compares the strongest candidates directly.
- When ContrastGnn is wrong it is usually wrong by a branch (median 27-60 hops on EPRIckt24) and confident, yet the true
  node is often in its top 5 (row 7: top-1 0.416, top-5 0.643). At bus faults 200-270 nodes sag by at least half the
  peak, so the decision is between many near-identical candidates.
- On size transfer the feeder-wide graph layers hurt (row 4: no-edge 0.869 vs 0.684 with layers). Here the tree is
  used only inside the shortlist, through pairwise relations, not by message passing over the whole feeder.

Stages:
1. Shortlist. ContrastGnn gives node embeddings h and logits s1 for every node. The K highest s1 per scenario are the
   candidates (``torch.topk`` on detached s1).
2. Rerank. One token per candidate (h, s1 relative to the best candidate, normalised depth), then ``rerank_layers``
   pair-attention layers. Attention logits get a learned bias from pairwise features, and messages carry them:
   tree hop distance and depth of the lowest common ancestor (both divided by the tree height), ancestor flags both
   ways, difference of s1, and differences of the eight within-scenario contrast ranks.
   The output is a residual r for each candidate.
3. Final logits. s = s1 for every node, plus r on the candidates. The residual head starts at zero, so an untrained
   reranker is exactly ContrastGnn, and all metrics (top-k, hop errors, val loss) stay defined over all nodes.

Leakage rules (tested in tests/models/test_peer_rerank.py):
- ``encode`` takes no target. Candidates come from the model's own scores only; the true node is never inserted, in
  training or in evaluation. If the shortlist misses it, the stage-1 logit still receives the gradient.
- Hop and ancestor relations come from the edge list (BFS tree from the source node), never from Distance_Matrices.
- Every feature is computed inside one scenario; nothing is shared across scenarios or feeders.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from models.proposed.contrast_gnn import (
    N_CONTRAST,
    SOURCE_TYPE,
    TYPE_CHANNEL,
    ContrastGnn,
    contrast_quantities,
    scenario_rank,
)
from models.proposed.sweep_gnn import build_rooted_tree

N_PAIR = 5 + N_CONTRAST  # hop, LCA depth, ancestor flags (2), s1 difference, contrast-rank differences
N_TOKEN_EXTRA = 2  # s1 minus the best candidate's s1, depth / tree height


# ---------------------------------------------------------------------------
# Tree relations (no parameters)
# ---------------------------------------------------------------------------


def parent_array(edge_index: np.ndarray, n_nodes: int, root: int) -> tuple[np.ndarray, np.ndarray]:
    """Parent (root points to itself) and depth of every node in the BFS tree from ``root``."""

    tree = build_rooted_tree(edge_index, n_nodes, root)
    parent = np.arange(n_nodes, dtype=np.int64)
    for depth in range(1, len(tree.levels)):
        parent[tree.levels[depth]] = tree.levels[depth - 1][tree.parent_local[depth]]
    return parent, tree.depth.astype(np.int64)


def lifting_table(parent: torch.Tensor, max_depth: int) -> torch.Tensor:
    """Binary-lifting table [L, N]: row k holds the 2^k-th ancestor (clamped at the root)."""

    n_levels = max(1, int(math.ceil(math.log2(max_depth + 1))))
    rows = [parent]
    for _ in range(1, n_levels):
        rows.append(rows[-1][rows[-1]])
    return torch.stack(rows)


def tree_lca(up: torch.Tensor, depth: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Lowest common ancestor of each (u, v) pair, any shape. ``up`` from ``lifting_table``."""

    du, dv = depth[u], depth[v]
    deeper = du >= dv
    a = torch.where(deeper, u, v)
    b = torch.where(deeper, v, u)
    gap = (du - dv).abs()
    for k in range(up.shape[0]):
        step = ((gap >> k) & 1).bool()
        a = torch.where(step, up[k][a], a)
    for k in reversed(range(up.shape[0])):
        ua, ub = up[k][a], up[k][b]
        differ = ua != ub
        a = torch.where(differ, ua, a)
        b = torch.where(differ, ub, b)
    return torch.where(a == b, a, up[0][a])


def pair_features(
    cand: torch.Tensor, s1_cand: torch.Tensor, rank_cand: torch.Tensor, up: torch.Tensor, depth: torch.Tensor,
    height: float,
) -> torch.Tensor:
    """[B, K, K, N_PAIR] relations between candidates i (rows) and j (columns)."""

    batch, k = cand.shape
    u = cand.unsqueeze(2).expand(batch, k, k)
    v = cand.unsqueeze(1).expand(batch, k, k)
    lca = tree_lca(up, depth, u, v)
    d_lca = depth[lca]
    hop = depth[u] + depth[v] - 2 * d_lca
    scale = max(float(height), 1.0)
    distinct = u != v
    u_above_v = (lca == u) & distinct
    v_above_u = (lca == v) & distinct
    feats = [
        (hop.to(s1_cand.dtype) / scale).unsqueeze(-1),
        (d_lca.to(s1_cand.dtype) / scale).unsqueeze(-1),
        u_above_v.to(s1_cand.dtype).unsqueeze(-1),
        v_above_u.to(s1_cand.dtype).unsqueeze(-1),
        (s1_cand.unsqueeze(2) - s1_cand.unsqueeze(1)).unsqueeze(-1),
        rank_cand.unsqueeze(2) - rank_cand.unsqueeze(1),
    ]
    return torch.cat(feats, dim=-1)


# ---------------------------------------------------------------------------
# Rerank layers
# ---------------------------------------------------------------------------


class PairAttentionLayer(nn.Module):
    """Multi-head attention over the K candidates with pairwise bias and pair-conditioned messages. Pre-norm residual."""

    def __init__(self, d: int, heads: int, n_pair: int, dropout: float) -> None:
        super().__init__()
        if d % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.heads, self.d_head = heads, d // heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.pair_bias = nn.Sequential(nn.Linear(n_pair, d), nn.GELU(), nn.Linear(d, heads))
        self.pair_value = nn.Linear(n_pair, d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, t: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
        batch, k, d = t.shape
        q, key, val = self.qkv(self.norm(t)).view(batch, k, 3, self.heads, self.d_head).unbind(dim=2)
        logits = torch.einsum("bihc,bjhc->bijh", q, key) / math.sqrt(self.d_head) + self.pair_bias(pair)
        att = self.drop(torch.softmax(logits, dim=2))  # over j
        edge = self.pair_value(pair).view(batch, k, k, self.heads, self.d_head)
        msg = torch.einsum("bijh,bjhc->bihc", att, val) + torch.einsum("bijh,bijhc->bihc", att, edge)
        t = t + self.drop(self.out(msg.reshape(batch, k, d)))
        return t + self.ffn(self.ffn_norm(t))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class PeerRerank(nn.Module):
    """ContrastGnn shortlist plus a pairwise reranker over the top ``candidates`` nodes. See the module docstring."""

    def __init__(
        self,
        in_channels: int = 9,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        candidates: int = 16,
        rerank_layers: int = 2,
        rerank_heads: int = 4,
        shortlist_weight: float = 1.0,
        **stage1_kwargs,
    ) -> None:
        super().__init__()
        if candidates < 2:
            raise ValueError("candidates must be >= 2")
        if rerank_layers < 1:
            raise ValueError("rerank_layers must be >= 1")
        if shortlist_weight < 0.0:
            raise ValueError("shortlist_weight must be >= 0")
        self.stage1 = ContrastGnn(in_channels=in_channels, hidden_dim=hidden_dim, dropout=dropout, **stage1_kwargs)
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.candidates = int(candidates)
        self.rerank_layers = int(rerank_layers)
        self.shortlist_weight = float(shortlist_weight)
        d = hidden_dim
        self.token_in = nn.Linear(d + N_TOKEN_EXTRA, d)
        self.layers = nn.ModuleList(PairAttentionLayer(d, rerank_heads, N_PAIR, dropout) for _ in range(rerank_layers))
        self.head_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)  # untrained reranker == ContrastGnn
        nn.init.zeros_(self.head.bias)
        self._trees: dict[tuple, dict[str, torch.Tensor | float]] = {}

    # -- passthroughs used by the harness and the factory ---------------------------------------------------------

    @property
    def scale_augment(self) -> float:
        return self.stage1.scale_augment

    @property
    def graph_layers(self) -> int:
        return self.stage1.graph_layers

    @property
    def has_training_loss(self) -> bool:
        return True  # shortlist loss and (optionally) augmentation

    # -- tree cache -------------------------------------------------------------------------------------------------

    def _tree(self, x: torch.Tensor, edge_index: torch.Tensor) -> dict[str, torch.Tensor | float]:
        n_nodes = int(x.shape[1])
        edges_cpu = edge_index.detach().cpu().numpy().astype(np.int64)
        digest = hashlib.sha1(np.ascontiguousarray(edges_cpu).tobytes()).hexdigest()
        key = (n_nodes, int(edges_cpu.shape[1]), digest, str(x.device))
        info = self._trees.get(key)
        if info is not None:
            return info
        types = x[0, :, TYPE_CHANNEL].detach().cpu().numpy().round().astype(np.int64)
        sources = np.flatnonzero(types == SOURCE_TYPE)
        root = int(sources[0]) if sources.size else 0
        parent, depth = parent_array(edges_cpu, n_nodes, root)
        height = int(depth.max())
        parent_t = torch.as_tensor(parent, device=x.device)
        info = {
            "up": lifting_table(parent_t, height),
            "depth": torch.as_tensor(depth, device=x.device),
            "height": float(height),
        }
        self._trees[key] = info
        return info

    # -- forward ----------------------------------------------------------------------------------------------------

    def shortlist(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage-1 embeddings [B, N, d], logits [B, N] and candidate indices [B, K] (top-K of the logits only)."""

        h, _ = self.stage1._hidden(x, edge_index)  # noqa: SLF001
        s1 = self.stage1.readout(h).squeeze(-1)
        k = min(self.candidates, int(s1.shape[1]))
        cand = torch.topk(s1.detach(), k, dim=1).indices
        return h, s1, cand

    def _logits(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(final logits, stage-1 logits), both [B, N]."""

        h, s1, cand = self.shortlist(x, edge_index)
        tree = self._tree(x, edge_index)
        batch, k = cand.shape
        d = h.shape[-1]
        h_c = torch.gather(h, 1, cand.unsqueeze(-1).expand(batch, k, d))
        s1_c = torch.gather(s1, 1, cand)
        rank = scenario_rank(contrast_quantities(x))
        rank = torch.nan_to_num(rank, nan=0.5)
        rank_c = torch.gather(rank, 1, cand.unsqueeze(-1).expand(batch, k, rank.shape[-1]))
        height = float(tree["height"])
        depth_c = tree["depth"][cand].to(h.dtype) / max(height, 1.0)
        rel = s1_c - s1_c.amax(dim=1, keepdim=True)
        t = self.token_in(torch.cat([h_c, rel.unsqueeze(-1), depth_c.unsqueeze(-1)], dim=-1))
        pair = pair_features(cand, s1_c, rank_c, tree["up"], tree["depth"], height)
        for layer in self.layers:
            t = layer(t, pair)
        r = self.head(self.head_norm(t)).squeeze(-1)
        return s1.scatter_add(1, cand, r), s1

    def encode(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Logits over all nodes. ``features`` is [nodes, channels] or [batch, nodes, channels]. Takes no target."""

        if features.dim() == 2:
            x, squeeze = features.unsqueeze(0), True
        elif features.dim() == 3:
            x, squeeze = features, False
        else:
            raise ValueError(f"features must be 2-D or 3-D, got {tuple(features.shape)}")
        logits = self._logits(x, edge_index)[0]
        return logits.squeeze(0) if squeeze else logits

    def training_loss(
        self, features: torch.Tensor, edge_index: torch.Tensor, targets: torch.Tensor, feeder: str,
        criterion: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(loss to backpropagate, final cross-entropy for logging).

        Loss = CE(final logits) + shortlist_weight * CE(stage-1 logits). The second term keeps the shortlist good on its
        own, since the reranker can only reorder nodes that stage 1 puts in the top K. Targets enter the loss only.
        """

        del feeder
        x = features.unsqueeze(0) if features.dim() == 2 else features
        x = self.stage1.augment_scale(x)
        final, s1 = self._logits(x, edge_index)
        ce = criterion(final, targets)
        if self.shortlist_weight <= 0.0:
            return ce, ce
        return ce + self.shortlist_weight * criterion(s1, targets), ce

    def forward(self, graph) -> torch.Tensor:
        return self.encode(graph.x, graph.edge_index)
