"""ContrastGnn: a node encoder with tabular-model strength plus edge-conditioned attention over the feeder graph.

Why this design (evidence from the P4REST runs):
- A single training-free rule (for example the node with the smallest |fault - prefault| voltage magnitude, or with
  the largest within-type z-score of voltage sag plus angle change) already reaches Top-1 around 0.66 on DISCOp21,
  while GGNN and SweepGnn stay near 0.40 even on the same four training feeders. The signal is "how does this node
  compare with the rest of the feeder in this scenario", which mean-aggregating message passing does not compute.
- Tree ensembles beat plain MLPs on per-node tabular features; numeric embeddings close much of that gap
  (Gorishniy et al., NeurIPS 2022).

Blocks (each one has an ablation switch):
A. Scenario-relative inputs, computed in the model from the nine released channels, no parameters: raw channels,
   fault-minus-prefault differences, log ratios, and for eight contrast quantities their within-scenario rank,
   max-normalised value and within-node-type z-score (``N_FEATURES`` = 43).
B. Numeric embedding (``periodic`` or ``linear``), projection, node-type embedding, depth encoding, then residual
   MLP blocks with FiLM by node type.
C. ``graph_layers`` relational layers: GATv2-style attention over feeder edges, conditioned on derived edge features
   (endpoint differences of the contrast quantities and of their ranks, parent/child flag), an optional scenario
   context vector (mean || max over nodes) and a feed-forward block. Pre-norm residual, no zero initialisation, so
   the graph is used from the first layer. ``graph_layers=0`` with ``use_depth=False`` removes every use of edges.
"""

from __future__ import annotations

import hashlib
import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data.measurement_noise import augment_measurements
from models.proposed.sweep_gnn import DEPTH_ENC_DIM, build_rooted_tree, depth_encoding

TYPE_CHANNEL = 8
SOURCE_TYPE = 4
CONTRAST_NAMES = (
    "|dI_mag|", "|dI_ang|", "|dV_mag|", "|dV_ang|", "V_sag", "log V_f/V_p (eps 1e-3)", "log V_f/V_p (eps 1e-2)",
    "I_mag_f",
)
N_CONTRAST = len(CONTRAST_NAMES)
N_BASE = 8 + 4 + 4 + 3  # raw channels, signed differences, absolute differences, log ratios
N_FEATURES = N_BASE + 3 * N_CONTRAST  # 43
N_EDGE_RAW = 2 * N_CONTRAST + 1  # contrast differences, rank differences, parent/child flag
EMBEDDINGS = ("periodic", "linear")


# ---------------------------------------------------------------------------
# A. Scenario-relative inputs (no parameters)
# ---------------------------------------------------------------------------


def _log_ratio(num: torch.Tensor, den: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.log1p((num.clamp_min(0.0) / (den.clamp_min(0.0) + eps)).clamp(max=1e4))


def base_features(x: torch.Tensor) -> torch.Tensor:
    """Raw channels, fault-minus-prefault differences (signed and absolute) and log ratios: [B, N, 19]."""

    diff = x[..., 0:4] - x[..., 4:8]
    ratios = torch.stack(
        [_log_ratio(x[..., 2], x[..., 6], 1e-3), _log_ratio(x[..., 2], x[..., 6], 1e-2),
         _log_ratio(x[..., 0], x[..., 4], 1e-3)],
        dim=-1,
    )
    return torch.cat([x[..., :8], diff, diff.abs(), ratios], dim=-1)


def contrast_quantities(x: torch.Tensor) -> torch.Tensor:
    """The eight per-node quantities that are compared across the feeder: [B, N, 8] (order of CONTRAST_NAMES)."""

    diff = x[..., 0:4] - x[..., 4:8]
    return torch.stack(
        [diff[..., 0].abs(), diff[..., 1].abs(), diff[..., 2].abs(), diff[..., 3].abs(), x[..., 6] - x[..., 2],
         _log_ratio(x[..., 2], x[..., 6], 1e-3), _log_ratio(x[..., 2], x[..., 6], 1e-2), x[..., 0]],
        dim=-1,
    )


def scenario_rank(q: torch.Tensor, deadband: torch.Tensor | None = None) -> torch.Tensor:
    """Midrank per quantity, with an optional per-quantity tie tolerance."""

    batch, n_nodes, n_q = q.shape
    flat = q.permute(0, 2, 1).reshape(batch * n_q, n_nodes).contiguous()
    ordered, _ = torch.sort(flat, dim=1)
    if deadband is None:
        left = torch.searchsorted(ordered, flat, right=False)
        right = torch.searchsorted(ordered, flat, right=True)
    else:
        radius = deadband.to(q).repeat(batch).unsqueeze(1)
        left = torch.searchsorted(ordered, flat - radius, right=False)
        right = torch.searchsorted(ordered, flat + radius, right=True)
    pct = (left + right).to(q.dtype) / (2.0 * n_nodes)
    return pct.reshape(batch, n_q, n_nodes).permute(0, 2, 1)


def max_normalised(q: torch.Tensor) -> torch.Tensor:
    return q / (q.abs().amax(dim=1, keepdim=True) + 1e-6)


def within_group_z(q: torch.Tensor, groups: torch.Tensor, n_groups: int) -> torch.Tensor:
    """Two-pass z-score within each node group (node type), per scenario. Groups with one node give 0."""

    one_hot = F.one_hot(groups, n_groups).to(q.dtype)  # [N, G]
    count = one_hot.sum(dim=0).clamp_min(1.0)  # [G]
    mean = torch.einsum("bnc,ng->bgc", q, one_hot) / count[None, :, None]
    centred = q - mean[:, groups]
    var = torch.einsum("bnc,ng->bgc", centred * centred, one_hot) / count[None, :, None]
    z = centred / (var.sqrt()[:, groups] + 1e-6)
    single = (one_hot.sum(dim=0) < 2.0)[groups]
    z = torch.where(single[None, :, None], torch.zeros_like(z), z)
    return z.clamp(-10.0, 10.0)


ANGLE_NAMES = ("dV_ang drop", "|dV_ang| - nbr max", "V_sag - nbr max", "dV_ang drop - nbr max")
N_ANGLE = 2 * len(ANGLE_NAMES)  # within-scenario rank and within-type z of each quantity


def neighbour_max(q: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Max of q over each node's graph neighbours (both edge directions), [B, N, C]. Isolated nodes get their own value."""

    batch, n_nodes, n_q = q.shape
    ends = torch.cat([dst, src])
    starts = torch.cat([src, dst])
    index = ends.view(1, -1, 1).expand(batch, -1, n_q)
    peak = torch.full_like(q, float("-inf")).scatter_reduce(1, index, q[:, starts], reduce="amax", include_self=True)
    return torch.where(torch.isinf(peak), q, peak)


def angle_features(
    x: torch.Tensor, groups: torch.Tensor, n_groups: int, src: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor:
    """Voltage-angle block (8 features, opt-in): rank and within-type z of the angle drop and of three local peaks.

    Chosen from a rule probe on the four training feeders only (EPRIckt5, IEEE123, IEEE34, DISCOp23; no test or fresh
    feeder): for bus faults the signed angle drop beats |dV_ang| on IEEE123, and "value minus neighbour max" gives far
    better median ranks. Every quantity is computed inside one scenario from the nine channels plus the graph, and only
    enters as rank / z, so the absolute per-feeder scale of the release does not reach the model.
    """

    drop = x[..., 7] - x[..., 3]  # prefault angle - fault angle
    absd = (x[..., 3] - x[..., 7]).abs()
    sag = x[..., 6] - x[..., 2]
    base = torch.stack([absd, sag, drop], dim=-1)
    local = base - neighbour_max(base, src, dst)
    q = torch.cat([drop.unsqueeze(-1), local], dim=-1)
    feats = torch.cat([scenario_rank(q), within_group_z(q, groups, n_groups)], dim=-1)
    return torch.nan_to_num(feats, nan=0.0, posinf=10.0, neginf=-10.0)


def node_features(
    x: torch.Tensor, groups: torch.Tensor, n_groups: int, deadband: torch.Tensor | None = None,
    observed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All 43 node features, plus the contrast quantities and their ranks (reused for edge features)."""

    if observed is not None:
        visible_features, visible_q, visible_rank = node_features(x[:, observed], groups[observed], n_groups, deadband)
        shape = x.shape[:2]
        feats = x.new_zeros((*shape, N_FEATURES))
        q = x.new_zeros((*shape, N_CONTRAST))
        rank = torch.zeros_like(q)
        feats[:, observed], q[:, observed], rank[:, observed] = visible_features, visible_q, visible_rank
        return feats, q, rank
    q = contrast_quantities(x)
    rank = scenario_rank(q) if deadband is None else scenario_rank(q, deadband)
    feats = torch.cat([base_features(x), rank, max_normalised(q), within_group_z(q, groups, n_groups)], dim=-1)
    return torch.nan_to_num(feats, nan=0.0, posinf=10.0, neginf=-10.0), q, rank


# ---------------------------------------------------------------------------
# B. Numeric embedding and the tabular node encoder
# ---------------------------------------------------------------------------


class NumericEmbedding(nn.Module):
    """One small embedding per scalar feature: periodic (sin/cos of learned frequencies) or linear, then ReLU."""

    def __init__(self, n_features: int, d_embed: int, kind: str = "periodic", n_frequencies: int = 8,
                 sigma: float = 1.0) -> None:
        super().__init__()
        if kind not in EMBEDDINGS:
            raise ValueError(f"numeric_embedding must be one of {EMBEDDINGS}")
        self.kind = kind
        if kind == "periodic":
            self.frequencies = nn.Parameter(torch.randn(n_features, n_frequencies) * sigma)
            in_dim = 2 * n_frequencies
        else:
            self.register_parameter("frequencies", None)
            in_dim = 1
        bound = 1.0 / math.sqrt(in_dim)
        self.weight = nn.Parameter(torch.empty(n_features, in_dim, d_embed).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(n_features, d_embed))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.frequencies is not None:
            angles = 2.0 * math.pi * values.unsqueeze(-1) * self.frequencies
            phi = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        else:
            phi = values.unsqueeze(-1)
        out = torch.einsum("bnfi,fio->bnfo", phi, self.weight) + self.bias
        return F.relu(out).flatten(start_dim=-2)

class TypedResidualBlock(nn.Module):
    """Pre-norm residual MLP; FiLM by node type when typed (initialised to the identity modulation)."""

    def __init__(self, d: int, n_types: int, typed: bool, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.film = nn.Embedding(n_types, 2 * d) if typed else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, h: torch.Tensor, node_type: torch.Tensor) -> torch.Tensor:
        z = self.norm(h)
        if self.film is not None:
            gamma, beta = self.film(node_type).chunk(2, dim=-1)
            z = z * (1.0 + gamma) + beta
        return h + self.ff(z)


# ---------------------------------------------------------------------------
# C. Relational layers
# ---------------------------------------------------------------------------


class _AttentionWeights(NamedTuple):
    node: torch.Tensor
    node_bias: torch.Tensor
    edge: torch.Tensor


class RelationalLayer(nn.Module):
    """Edge-conditioned GATv2-style attention, optional scenario context, feed-forward. Pre-norm residual."""

    def __init__(self, d: int, heads: int, d_edge: int, dropout: float, virtual_node: bool) -> None:
        super().__init__()
        if d % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.heads = heads
        self.attn_norm = nn.LayerNorm(d)
        self.attn_src = nn.Linear(d, d, bias=False)
        self.attn_dst = nn.Linear(d, d, bias=False)
        self.attn_edge = nn.Linear(d_edge, d, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(heads, d // heads))
        nn.init.xavier_uniform_(self.attn_vec)
        self.attn_msg = nn.Linear(d, d)
        self.attn_msg_edge = nn.Linear(d_edge, d, bias=False)
        self.attn_out = nn.Linear(d, d)
        self.virtual_node = virtual_node
        if virtual_node:
            self.ctx_norm = nn.LayerNorm(d)
            self.ctx = nn.Linear(2 * d, d)
        self.ffn_norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def _pack_attention(self) -> _AttentionWeights:
        node = torch.cat([self.attn_src.weight, self.attn_dst.weight, self.attn_msg.weight])
        zero_bias = torch.zeros_like(self.attn_msg.bias)
        bias = torch.cat([zero_bias, zero_bias, self.attn_msg.bias])
        edge = torch.cat([self.attn_edge.weight, self.attn_msg_edge.weight])
        return _AttentionWeights(node, bias, edge)

    def forward(
        self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, edge: torch.Tensor,
        observed: torch.Tensor | None = None,
        *, packed: _AttentionWeights | None = None,
    ) -> torch.Tensor:
        batch, n_nodes, d = h.shape
        heads, dh = self.heads, d // self.heads
        z = self.attn_norm(h)
        if packed is not None:
            projected_src, projected_dst, projected_msg = F.linear(z, packed.node, packed.node_bias).chunk(3, dim=-1)
            pre = projected_src[:, src] + projected_dst[:, dst]
            projected_msg = projected_msg[:, src]
            attention_edge, packed_msg_edge = F.linear(edge, packed.edge).chunk(2, dim=-1)
        elif src.numel() > n_nodes:
            # A node with multiple incident edges needs each projection only once.
            pre = self.attn_src(z)[:, src] + self.attn_dst(z)[:, dst]
            projected_msg = self.attn_msg(z)[:, src]
        else:
            z_src = z[:, src]
            pre = self.attn_src(z_src) + self.attn_dst(z[:, dst])
            projected_msg = self.attn_msg(z_src)
        pre = pre + (self.attn_edge(edge) if packed is None else attention_edge)
        score = (F.leaky_relu(pre, 0.2).view(batch, -1, heads, dh) * self.attn_vec).sum(dim=-1)  # [B, E, H]
        index = dst.view(1, -1, 1).expand(batch, -1, heads)
        peak = torch.full((batch, n_nodes, heads), float("-inf"), dtype=score.dtype, device=score.device)
        peak = peak.scatter_reduce(1, index, score, reduce="amax", include_self=True)
        weight = torch.exp(score - peak[:, dst])
        total = torch.zeros(batch, n_nodes, heads, dtype=score.dtype, device=score.device).index_add_(1, dst, weight)
        alpha = weight / (total[:, dst] + 1e-16)
        message_edge = self.attn_msg_edge(edge) if packed is None else packed_msg_edge
        message = (projected_msg + message_edge).view(batch, -1, heads, dh) * alpha.unsqueeze(-1)
        gathered = torch.zeros(batch, n_nodes, heads, dh, dtype=h.dtype, device=h.device).index_add_(1, dst, message)
        h = h + self.attn_out(gathered.reshape(batch, n_nodes, d))
        if self.virtual_node:
            c = self.ctx_norm(h if observed is None else h[:, observed])
            h = h + self.ctx(torch.cat([c.mean(dim=1), c.amax(dim=1)], dim=-1)).unsqueeze(1)
        return h + self.ffn(self.ffn_norm(h))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class _NodeInputs(NamedTuple):
    features: torch.Tensor
    contrast: torch.Tensor
    rank: torch.Tensor
    node_type: torch.Tensor

    def select(self, indices: torch.Tensor) -> _NodeInputs:
        return _NodeInputs(self.features[indices], self.contrast[indices], self.rank[indices], self.node_type)


def _raw_edge_inputs(q, rank, info, observed=None):
    src, dst = info["src"], info["dst"]
    direction = info["direction"].view(1, -1, 1).expand(q.shape[0], -1, 1)
    electrical = torch.cat([q[:, src] - q[:, dst], rank[:, src] - rank[:, dst]], dim=-1)
    if observed is not None:
        electrical = electrical * (observed[src] & observed[dst])[None, :, None]
    return torch.cat([electrical, direction], dim=-1)


class ContrastGnn(nn.Module):
    """Scenario-relative tabular node encoder plus edge-conditioned attention. See the module docstring."""

    def __init__(
        self,
        in_channels: int = 9,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        n_types: int = 11,
        graph_layers: int = 2,
        mlp_blocks: int = 2,
        heads: int = 4,
        numeric_embedding: str = "periodic",
        virtual_node: bool = True,
        use_depth: bool = True,
        typed: bool = True,
        d_embed: int = 8,
        n_frequencies: int = 8,
        d_edge: int = 32,
        angle_block: bool = False,
        scale_augment: float = 0.0,
        align_weight: float = 0.0,
        align_momentum: float = 0.99,
        rank_deadband: list[float] | None = None,
        noise_augment: bool = False,
        noise_min_db: float = 35.0,
        noise_rms: dict[str, list[float]] | None = None,
        noise_seed: int = 0,
        angle_mode: str = "full",
        angle_seed: int = 0,
        sparse_observations: bool = False,
        signed_current_rank: bool = False,
        device_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        if in_channels != 9:
            raise ValueError("ContrastGnn expects the nine released channels (8 electrical + node type)")
        if hidden_dim < 1 or graph_layers < 0 or mlp_blocks < 0 or heads < 1:
            raise ValueError("hidden_dim and heads must be >= 1; graph_layers and mlp_blocks must be >= 0")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.n_types = n_types
        if not math.isfinite(device_loss_weight) or device_loss_weight < 0:
            raise ValueError("device_loss_weight must be finite and nonnegative")
        self.device_loss_weight = device_loss_weight
        self.graph_layers = graph_layers
        self.mlp_blocks = mlp_blocks
        self.heads = heads
        self.numeric_embedding = numeric_embedding
        self.virtual_node = virtual_node
        self.use_depth = use_depth
        self.typed = typed
        self.d_embed = d_embed
        self.angle_block = angle_block
        if angle_mode not in {"full", "masked", "dropout30"}:
            raise ValueError("angle_mode must be full, masked or dropout30")
        self.angle_mode = angle_mode
        self._angle_seed = angle_seed
        self._angle_generator: torch.Generator | None = None
        if scale_augment < 0.0 or align_weight < 0.0 or not 0.0 <= align_momentum < 1.0:
            raise ValueError("scale_augment and align_weight must be >= 0, align_momentum in [0, 1)")
        self.scale_augment = float(scale_augment)
        self.align_weight = float(align_weight)
        self.align_momentum = float(align_momentum)
        deadband = None if rank_deadband is None else torch.tensor(rank_deadband, dtype=torch.float32)
        if deadband is not None and (
            deadband.shape != (N_CONTRAST,) or not torch.isfinite(deadband).all() or (deadband < 0).any()
        ):
            raise ValueError(f"rank_deadband must contain {N_CONTRAST} finite nonnegative widths")
        self.register_buffer("rank_deadband", deadband, persistent=False)
        self.noise_min_db = noise_min_db
        self.noise_augment = noise_augment
        self._noise_rms = noise_rms or {}
        self._noise_seed = noise_seed
        self._noise_generator: torch.Generator | None = None
        # Running per-feeder, per-node-type mean and std of the node embedding (training only, not saved).
        self._domain_stats: dict[str, dict[str, torch.Tensor]] = {}
        d = hidden_dim
        self.signed_current_rank = signed_current_rank
        n_in = N_FEATURES + int(signed_current_rank) + (N_ANGLE if angle_block else 0)
        self.n_input_features = n_in
        self.num_emb = NumericEmbedding(n_in, d_embed, numeric_embedding, n_frequencies)
        self.in_proj = nn.Linear(n_in * d_embed, d)
        self.type_emb = nn.Embedding(n_types, d) if typed else None
        self.observed_proj = nn.Linear(1, d, bias=False) if sparse_observations else None
        self.depth_proj = nn.Linear(DEPTH_ENC_DIM, d) if use_depth else None
        self.blocks = nn.ModuleList(TypedResidualBlock(d, n_types, typed, dropout) for _ in range(mlp_blocks))
        self.edge_mlp = nn.Sequential(nn.Linear(N_EDGE_RAW + 2 * int(signed_current_rank), d_edge), nn.GELU()) if graph_layers > 0 else None
        self.layers = nn.ModuleList(RelationalLayer(d, heads, d_edge, dropout, virtual_node) for _ in range(graph_layers))
        self.readout = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))
        self._graphs: dict[tuple, dict[str, torch.Tensor]] = {}

    def _graph_info(self, x: torch.Tensor, edge_index: torch.Tensor) -> dict[str, torch.Tensor]:
        """Edge endpoints, parent/child flag and node depth for this feeder, cached by the content of edge_index."""

        n_nodes = int(x.shape[1])
        edges_cpu = edge_index.detach().cpu().numpy().astype(np.int64)
        digest = hashlib.sha1(np.ascontiguousarray(edges_cpu).tobytes()).hexdigest()
        key = (n_nodes, int(edges_cpu.shape[1]), digest, str(x.device))
        info = self._graphs.get(key)
        if info is not None:
            return info
        types = x[0, :, TYPE_CHANNEL].detach().cpu().numpy().round().astype(np.int64)
        sources = np.flatnonzero(types == SOURCE_TYPE)
        root = int(sources[0]) if sources.size else 0
        depth = build_rooted_tree(edges_cpu, n_nodes, root).depth.astype(np.float32)
        src, dst = edges_cpu[0], edges_cpu[1]
        info = {
            "src": torch.as_tensor(src, device=x.device),
            "dst": torch.as_tensor(dst, device=x.device),
            "direction": torch.as_tensor(np.sign(depth[dst] - depth[src]).astype(np.float32), device=x.device),
            "depth": torch.as_tensor(depth, device=x.device),
        }
        self._graphs[key] = info
        return info

    def encode(self, features: torch.Tensor, edge_index: torch.Tensor, *, type_z: torch.Tensor | None = None) -> torch.Tensor:
        """Logits. ``features`` is [nodes, channels] or [batch, nodes, channels]."""

        if features.dim() == 2:
            x, squeeze = features.unsqueeze(0), True
        elif features.dim() == 3:
            x, squeeze = features, False
        else:
            raise ValueError(f"features must be 2-D or 3-D, got {tuple(features.shape)}")
        if type_z is not None and squeeze:
            type_z = type_z.unsqueeze(0)
        hidden, _ = self._hidden(x, edge_index) if type_z is None else self._hidden(x, edge_index, type_z=type_z)
        logits = self.readout(hidden).squeeze(-1)
        return logits.squeeze(0) if squeeze else logits

    def _prepare_node_inputs(self, x: torch.Tensor, observed: torch.Tensor | None = None) -> _NodeInputs:
        node_type = x[0, :, TYPE_CHANNEL].round().long().clamp(0, self.n_types - 1)
        groups = node_type if self.typed else torch.zeros_like(node_type)
        feats, q, rank = node_features(x, groups, self.n_types, self.rank_deadband, observed)
        return _NodeInputs(feats, q, rank, node_type)

    def _encode_prepared(
        self, x: torch.Tensor, edges: torch.Tensor, prepared: _NodeInputs, *, type_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden, _ = self._hidden(x, edges, prepared=prepared, type_z=type_z)
        return self.readout(hidden).squeeze(-1)

    # -- training-only feeder-invariance tools -------------------------------------------------------------------

    def augment_scale(self, x: torch.Tensor) -> torch.Tensor:
        """Per-scenario random rescaling of current and voltage magnitudes (fault and prefault by the same factor).

        Ranks, z-scores, max-normalised values and (up to eps) log ratios are unchanged; raw values and differences are
        not. The model therefore cannot rely on the absolute, per-feeder min-max scale of the release. Factor
        exp(U(-r, r)) with r = scale_augment, drawn separately for current and voltage. Angles and node type untouched.
        """

        if self.scale_augment <= 0.0:
            return x
        batch = x.shape[0]
        r = self.scale_augment
        log_s = (torch.rand(batch, 1, 2, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * r
        s_i, s_v = log_s.exp().unbind(dim=-1)
        x = x.clone()
        x[..., 0] = x[..., 0] * s_i
        x[..., 4] = x[..., 4] * s_i
        x[..., 2] = x[..., 2] * s_v
        x[..., 6] = x[..., 6] * s_v
        return x

    def alignment_loss(self, h: torch.Tensor, node_type: torch.Tensor, feeder: str) -> torch.Tensor:
        """Type-conditional moment alignment: pull this feeder's per-type embedding mean/std towards the other feeders.

        Batches hold one feeder, so a feeder discriminator would only learn the batch's label; running statistics per
        (feeder, node type) let one-feeder batches be compared with the rest. Only types seen in at least one other
        feeder contribute. The running statistics are updated after the loss with detached values.
        """

        n_types = self.n_types
        one_hot = F.one_hot(node_type, n_types).to(h.dtype)  # [N, T]
        count = one_hot.sum(dim=0)  # [T]
        present = count > 0
        mean = torch.einsum("bnd,nt->td", h, one_hot) / (h.shape[0] * count.clamp_min(1.0))[:, None]
        centred = h - mean[node_type].unsqueeze(0)
        var = torch.einsum("bnd,nt->td", centred * centred, one_hot) / (h.shape[0] * count.clamp_min(1.0))[:, None]
        std = (var + 1e-5).sqrt()
        others = [stats for name, stats in self._domain_stats.items() if name != feeder]
        loss = h.new_zeros(())
        if others:
            seen = torch.stack([stats["seen"] for stats in others])  # [F, T]
            weight = seen.to(h.dtype)
            denom = weight.sum(dim=0)  # [T]
            usable = present & (denom > 0)
            if bool(usable.any()):
                target_mean = (torch.stack([s["mean"] for s in others]) * weight[..., None]).sum(0) / denom.clamp_min(1)[:, None]
                target_std = (torch.stack([s["std"] for s in others]) * weight[..., None]).sum(0) / denom.clamp_min(1)[:, None]
                gap = (mean - target_mean).pow(2).mean(dim=-1) + (std - target_std).pow(2).mean(dim=-1)
                loss = gap[usable].mean()
        with torch.no_grad():
            stats = self._domain_stats.get(feeder)
            if stats is None:
                stats = {"mean": mean.detach().clone(), "std": std.detach().clone(), "seen": present.clone()}
                self._domain_stats[feeder] = stats
            else:
                m = self.align_momentum
                upd = present[:, None]
                first = (~stats["seen"] & present)[:, None]
                stats["mean"] = torch.where(first, mean.detach(), torch.where(upd, m * stats["mean"] + (1 - m) * mean.detach(), stats["mean"]))
                stats["std"] = torch.where(first, std.detach(), torch.where(upd, m * stats["std"] + (1 - m) * std.detach(), stats["std"]))
                stats["seen"] = stats["seen"] | present
        return loss

    def training_loss(
        self, features: torch.Tensor, edge_index: torch.Tensor, targets: torch.Tensor, feeder: str,
        criterion: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(loss to backpropagate, cross-entropy for logging). Uses augmentation and alignment when switched on."""

        x = features.unsqueeze(0) if features.dim() == 2 else features
        x = self.augment_scale(x)
        x = self.augment_measurement_noise(x, feeder)
        h, node_type = self._hidden(x, edge_index)
        logits = self.readout(h).squeeze(-1)
        ce = criterion(logits, targets)
        loss = ce
        if self.device_loss_weight:
            same_type = node_type[None, :] == node_type[targets][:, None]
            type_log_mass = torch.logsumexp(logits.masked_fill(~same_type, -torch.inf), dim=1)
            device_loss = (torch.logsumexp(logits, dim=1) - type_log_mass).mean()
            loss = loss + self.device_loss_weight * device_loss
        if self.align_weight > 0.0:
            loss = loss + self.align_weight * self.alignment_loss(h, node_type, feeder)
        return loss, ce

    @property
    def has_training_loss(self) -> bool:
        return self.scale_augment > 0.0 or self.align_weight > 0.0 or self.noise_augment or self.device_loss_weight > 0.0

    def augment_measurement_noise(self, x: torch.Tensor, feeder: str) -> torch.Tensor:
        if not self.training or not self.noise_augment:
            return x
        if self._noise_generator is None or self._noise_generator.device != x.device:
            self._noise_generator = torch.Generator(device=x.device).manual_seed(self._noise_seed)
        return augment_measurements(x, self._noise_rms[feeder], self._noise_generator, self.noise_min_db)

    def mask_angles(self, x: torch.Tensor) -> torch.Tensor:
        """Mask raw angles before deriving any node or edge contrasts. Draw once per scenario."""
        if self.angle_mode == "full" or (self.angle_mode == "dropout30" and not self.training):
            return x
        masked = x.clone()
        angles = masked[..., 1:8:2]
        if self.angle_mode == "masked":
            angles.zero_()
        else:
            if self._angle_generator is None or self._angle_generator.device != x.device:
                self._angle_generator = torch.Generator(device=x.device).manual_seed(self._angle_seed)
            selected = torch.rand((len(x), 1, 1), device=x.device, generator=self._angle_generator) < 0.30
            angles.masked_fill_(selected, 0)
        return masked

    def _hidden(
        self, x: torch.Tensor, edge_index: torch.Tensor, *, observed: torch.Tensor | None = None,
        info: dict[str, torch.Tensor] | None = None,
        extra_embedding: torch.Tensor | None = None,
        type_z: torch.Tensor | None = None,
        prepared: _NodeInputs | None = None,
        raw_edge_inputs: torch.Tensor | None = None,
        packed_layers: tuple[_AttentionWeights, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Node embeddings [B, N, d] before the readout, and node types [N]."""

        if x.shape[-1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} channels, got {x.shape[-1]}")
        x = self.mask_angles(x)
        feats, q, rank, node_type = self._prepare_node_inputs(x, observed) if prepared is None else prepared
        if type_z is not None:
            if type_z.shape != q.shape:
                raise ValueError("type_z must match the shape of the per-node contrast quantities")
            feats = torch.cat([feats[..., :-N_CONTRAST], type_z], dim=-1)
        if self.signed_current_rank:
            rise = x[..., 0:1] - x[..., 4:5]
            if observed is None:
                rise_rank = scenario_rank(rise)
            else:
                rise_rank = torch.zeros_like(rise)
                rise_rank[:, observed] = scenario_rank(rise[:, observed])
            feats = torch.cat((feats, rise_rank), dim=-1)
            q = torch.cat((q, rise), dim=-1)
            rank = torch.cat((rank, rise_rank), dim=-1)
        if info is None and (self.use_depth or self.layers or self.angle_block):
            info = self._graph_info(x, edge_index)
        if self.angle_block:
            if observed is not None:
                raise ValueError("angle_block requires complete observations")
            groups = node_type if self.typed else torch.zeros_like(node_type)
            feats = torch.cat([feats, angle_features(x, groups, self.n_types, info["src"], info["dst"])], dim=-1)
        h = self.in_proj(self.num_emb(feats))
        if extra_embedding is not None:
            h = h + extra_embedding
        if self.observed_proj is not None and observed is not None:
            h = h + self.observed_proj(observed.to(h.dtype).unsqueeze(-1)).unsqueeze(0)
        if self.type_emb is not None:
            h = h + self.type_emb(node_type).unsqueeze(0)
        if self.depth_proj is not None:
            h = h + self.depth_proj(depth_encoding(info["depth"])).unsqueeze(0)
        for block in self.blocks:
            h = block(h, node_type)
        if self.layers:
            src, dst = info["src"], info["dst"]
            edge = self.edge_mlp(_raw_edge_inputs(q, rank, info, observed) if raw_edge_inputs is None else raw_edge_inputs)
            if packed_layers is None:
                for layer in self.layers:
                    h = layer(h, src, dst, edge, observed)
            else:
                for layer, packed in zip(self.layers, packed_layers, strict=True):
                    h = layer(h, src, dst, edge, observed, packed=packed)
        return h, node_type

    def forward(self, graph) -> torch.Tensor:
        """Logits [n_nodes] for one graph, or [batch, n_nodes] if x is 3-D."""

        return self.encode(graph.x, graph.edge_index)
