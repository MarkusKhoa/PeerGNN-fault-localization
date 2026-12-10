"""Training-free, hand-written fault locators ("rules").

A rule gives every node of one scenario a score from the nine released channels, with no learning and no use of the
fault label. The node with the highest score is the answer. The rule list is fixed here, before any result is read:

* ``abs:<signal>``   a textbook-style threshold: the node whose raw signal is largest (eight signals);
* ``z:<signal>``     the same signal compared with the other nodes of the same type in the scenario (z-score);
* ``zc:<name>``      equal-weight sums of those z-scores (nothing is fitted);
* ``upstream_q*``    the node closest to the source among the q % most deviating nodes;
* ``jordan_q*``      the centre (smallest largest-distance) of the q % most deviating nodes.

Channels: 0-3 are fault-time current magnitude and angle, voltage magnitude and angle; 4-7 are the same four readings
before the fault; 8 is the node type (source nodes have type 4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

TYPE_CHANNEL = 8
SOURCE_TYPE = 4
Z_CLIP = 10.0
EPS = 1e-6
MAX_GROUP = 100  # the most deviating group never has more than this many nodes (keeps the centre search cheap)
GROUP_FRACTIONS = {"q1": 0.01, "q5": 0.05}

SIGNALS = (
    "dI_mag",  # |fault - prefault| current magnitude
    "dI_ang",  # |fault - prefault| current angle
    "dV_mag",  # |fault - prefault| voltage magnitude
    "dV_ang",  # |fault - prefault| voltage angle
    "v_sag",  # prefault voltage minus fault voltage
    "i_fault",  # fault-time current magnitude
    "v_low",  # minus the fault-time voltage (lowest voltage scores highest)
    "v_drop_ratio",  # minus log(1 + fault voltage / prefault voltage)
)
COMBOS = {
    "sag+dVang": ("v_sag", "dV_ang"),
    "dV+dI": ("dV_mag", "dI_mag"),
    "all": SIGNALS,
}
STRUCTURE_RULES = tuple(f"{kind}_{q}" for kind in ("upstream", "jordan") for q in GROUP_FRACTIONS)
SIGNAL_RULES = (
    tuple(f"abs:{s}" for s in SIGNALS) + tuple(f"z:{s}" for s in SIGNALS) + tuple(f"zc:{c}" for c in COMBOS)
)
RULE_NAMES = SIGNAL_RULES + STRUCTURE_RULES
# Added AFTER the 23 fixed rules had been scored, once the example scenario showed the fault node changing least:
# the node whose raw signal is SMALLEST. Exploratory; never used to choose a rule.
EXPLORATORY_RULES = tuple(f"smallest:{s}" for s in SIGNALS)


def rule_family(name: str) -> str:
    if name in EXPLORATORY_RULES:
        return "exploratory"
    if name.startswith("abs:"):
        return "absolute"
    if name.startswith(("z:", "zc:")):
        return "relative"
    if name in STRUCTURE_RULES:
        return "structure"
    return "baseline"


def node_signals(x: np.ndarray) -> dict[str, np.ndarray]:
    """The eight per-node signals of a [B, N, 9] block, each [B, N] float64."""

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] < 8:
        raise ValueError(f"x must be [batch, nodes, >=8 channels], got {x.shape}")
    fault_i, fault_ia, fault_v, fault_va = (x[..., k] for k in range(4))
    pre_i, pre_ia, pre_v, pre_va = (x[..., k] for k in range(4, 8))
    return {
        "dI_mag": np.abs(fault_i - pre_i),
        "dI_ang": np.abs(fault_ia - pre_ia),
        "dV_mag": np.abs(fault_v - pre_v),
        "dV_ang": np.abs(fault_va - pre_va),
        "v_sag": pre_v - fault_v,
        "i_fault": fault_i,
        "v_low": -fault_v,
        "v_drop_ratio": -np.log1p(np.clip(fault_v, 0.0, None) / (np.clip(pre_v, 0.0, None) + 1e-3)),
    }


def within_type_z(values: np.ndarray, types: np.ndarray) -> np.ndarray:
    """Z-score of each node among the nodes of its own type in the same scenario, clipped; a lone node gets 0."""

    out = np.zeros_like(values, dtype=np.float64)
    for node_type in np.unique(types):
        index = np.flatnonzero(types == node_type)
        if index.size < 2:
            continue
        block = values[:, index]
        z = (block - block.mean(axis=1, keepdims=True)) / (block.std(axis=1, keepdims=True) + EPS)
        out[:, index] = np.clip(z, -Z_CLIP, Z_CLIP)
    return out


@dataclass(frozen=True)
class FeederContext:
    """Topology facts the structure rules need: distance from the source and all-pairs hops."""

    depth: np.ndarray  # [N]
    hops: np.ndarray  # [N, N]

    @classmethod
    def from_hops(cls, hops: np.ndarray, types: np.ndarray) -> FeederContext:
        sources = np.flatnonzero(np.rint(types).astype(np.int64) == SOURCE_TYPE)
        root = int(sources[0]) if sources.size else 0
        return cls(depth=np.asarray(hops[root], dtype=np.float64), hops=np.asarray(hops))

    @classmethod
    def from_edge_index(cls, edge_index: Any, types: np.ndarray) -> FeederContext:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import shortest_path

        edges = np.asarray(edge_index.detach().cpu().numpy() if hasattr(edge_index, "detach") else edge_index)
        n_nodes = int(types.shape[0])
        adjacency = coo_matrix((np.ones(edges.shape[1]), (edges[0], edges[1])), shape=(n_nodes, n_nodes))
        hops = shortest_path(adjacency, directed=False, unweighted=True)
        if not np.isfinite(hops).all():
            raise ValueError("feeder graph is not connected")
        return cls.from_hops(hops.astype(np.int32), types)


def _group_size(n_nodes: int, fraction: float) -> int:
    return int(min(MAX_GROUP, max(1, math.ceil(fraction * n_nodes))))


def _top_group(deviation: np.ndarray, fraction: float) -> np.ndarray:
    k = _group_size(deviation.shape[1], fraction)
    return np.argpartition(-deviation, k - 1, axis=1)[:, :k]


def _upstream_scores(deviation: np.ndarray, depth: np.ndarray, fraction: float) -> np.ndarray:
    members = np.zeros(deviation.shape, dtype=bool)
    np.put_along_axis(members, _top_group(deviation, fraction), True, axis=1)
    return np.where(members, 1e6 - 1e3 * depth[None, :], 0.0) + np.clip(deviation, -100.0, 100.0)


def _jordan_scores(deviation: np.ndarray, hops: np.ndarray, fraction: float) -> np.ndarray:
    groups = _top_group(deviation, fraction)
    out = np.empty(deviation.shape, dtype=np.float64)
    for row in range(deviation.shape[0]):
        eccentricity = hops[:, groups[row]].max(axis=1)
        out[row] = -1e3 * eccentricity + np.clip(deviation[row], -100.0, 100.0)
    return out


def all_rule_scores(
    x: np.ndarray, types: np.ndarray, context: FeederContext | None = None, names: tuple[str, ...] = RULE_NAMES
) -> dict[str, np.ndarray]:
    """Scores [B, N] for every requested rule. Structure rules need ``context``."""

    types = np.rint(np.asarray(types)).astype(np.int64)
    signals = node_signals(x)
    z = {name: within_type_z(values, types) for name, values in signals.items()}
    combos = {name: np.mean([z[s] for s in members], axis=0) for name, members in COMBOS.items()}
    deviation = combos["all"]
    scores: dict[str, np.ndarray] = {}
    for name in names:
        if name.startswith("abs:"):
            scores[name] = signals[name[4:]]
        elif name.startswith("z:"):
            scores[name] = z[name[2:]]
        elif name.startswith("zc:"):
            scores[name] = combos[name[3:]]
        elif name in EXPLORATORY_RULES:
            scores[name] = -signals[name[len("smallest:") :]]
        elif name in STRUCTURE_RULES:
            if context is None:
                raise ValueError(f"rule {name} needs a FeederContext")
            kind, q = name.split("_")
            if kind == "upstream":
                scores[name] = _upstream_scores(deviation, context.depth, GROUP_FRACTIONS[q])
            else:
                scores[name] = _jordan_scores(deviation, context.hops, GROUP_FRACTIONS[q])
        else:
            raise KeyError(f"unknown rule {name!r}")
    return scores


def rank_ready(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Standardise each scenario and break exact ties at random (a fixed seed), so that ties never favour low node ids."""

    scores = np.asarray(scores, dtype=np.float64)
    standard = (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-12)
    return standard + rng.uniform(0.0, 1e-9, size=standard.shape)


class RuleScorer:
    """NodeScorer view of one rule, for code that scores one graph at a time. Never reads ``graph.y``."""

    def __init__(self, rule: str, context: FeederContext | None = None, seed: int = 0) -> None:
        if rule not in RULE_NAMES and rule not in EXPLORATORY_RULES:
            raise KeyError(f"unknown rule {rule!r}")
        self.rule = rule
        self.context = context
        self._rng = np.random.default_rng(seed)

    def score(self, graph: Any) -> np.ndarray:
        x = graph.x.detach().cpu().numpy() if hasattr(graph.x, "detach") else np.asarray(graph.x)
        x = x[None].astype(np.float64)
        types = np.rint(x[0, :, TYPE_CHANNEL]).astype(np.int64)
        context = self.context
        if self.rule in STRUCTURE_RULES and context is None:
            context = FeederContext.from_edge_index(graph.edge_index, types)
        scores = all_rule_scores(x, types, context, (self.rule,))[self.rule]
        return rank_ready(scores, self._rng)[0]
