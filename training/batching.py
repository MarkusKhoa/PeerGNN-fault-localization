"""Same-feeder mini-batches. Adaptive B from n_nodes * T with CUDA OOM backoff."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from training.dataset import ScenarioGraphDataset


def adaptive_batch_size(
    n_nodes: int,
    message_steps: int,
    *,
    max_batch: int,
    node_slot_budget: int,
    training: bool,
    eval_multiplier: int = 2,
) -> int:
    """B = min(max_batch, max(1, budget // (n_nodes * T))). Eval may use 2× budget."""

    if n_nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    if message_steps < 1:
        raise ValueError("message_steps must be >= 1")
    if max_batch < 1:
        raise ValueError("max_batch must be >= 1")
    if node_slot_budget < 1:
        raise ValueError("node_slot_budget must be >= 1")
    if eval_multiplier < 1:
        raise ValueError("eval_multiplier must be >= 1")
    budget = node_slot_budget if training else node_slot_budget * eval_multiplier
    raw = budget // (n_nodes * message_steps)
    return min(max_batch, max(1, raw))


@dataclass
class AdaptiveBatcher:
    """Per-(feeder, T) working batch size. Halves on CUDA OOM; never below 1."""

    max_batch: int
    node_slot_budget: int
    message_steps: int
    eval_multiplier: int = 2
    _working: dict[tuple[str, int, bool], int] = field(default_factory=dict)

    def batch_size(self, feeder: str, n_nodes: int, *, training: bool) -> int:
        """Current B for this feeder and T."""

        key = (feeder, self.message_steps, training)
        if key not in self._working:
            self._working[key] = adaptive_batch_size(
                n_nodes,
                self.message_steps,
                max_batch=self.max_batch,
                node_slot_budget=self.node_slot_budget,
                training=training,
                eval_multiplier=self.eval_multiplier,
            )
        return self._working[key]

    def halve(self, feeder: str, n_nodes: int, *, training: bool) -> int:
        """Halve B after OOM. Raises if already 1 (do not skip the cell)."""

        current = self.batch_size(feeder, n_nodes, training=training)
        if current <= 1:
            raise RuntimeError(
                f"CUDA OOM at batch_size=1 feeder={feeder} n_nodes={n_nodes} T={self.message_steps}"
            )
        reduced = max(1, current // 2)
        self._working[(feeder, self.message_steps, training)] = reduced
        return reduced

    def snapshot(self) -> dict[str, int]:
        """Loggable map of working batch sizes."""

        return {
            f"{feeder}|T{steps}|{'train' if training else 'eval'}": size
            for (feeder, steps, training), size in sorted(self._working.items())
        }


def stack_same_feeder(
    dataset: ScenarioGraphDataset,
    indices: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, int]:
    """Stack same-feeder scenarios: x [B, N, F], y [B], shared edge_index on `device`."""

    if indices.size < 1:
        raise ValueError("indices is empty")
    first_features, first_target, feeder = dataset.node_rows(int(indices[0]))
    n_nodes = int(first_features.shape[0])
    rows: list[torch.Tensor] = [torch.as_tensor(first_features, dtype=torch.float32)]
    targets: list[int] = [int(first_target)]
    first_feeder, first_fault, _local = dataset.record(int(indices[0]))
    for index in indices[1:]:
        features_row, target, row_feeder = dataset.node_rows(int(index))
        if row_feeder != feeder:
            raise ValueError(f"mixed feeders in one batch: {feeder} vs {row_feeder}")
        if int(features_row.shape[0]) != n_nodes:
            raise ValueError(f"mixed n_nodes in one batch: {n_nodes} vs {features_row.shape[0]}")
        rows.append(torch.as_tensor(features_row, dtype=torch.float32))
        targets.append(int(target))
    cache = dataset.feeder_cache(first_feeder, first_fault)
    stacked = torch.stack(rows, dim=0).to(device)
    labels = torch.tensor(targets, dtype=torch.long, device=device)
    return stacked, labels, cache.edge_index.to(device), feeder, n_nodes


def feeder_chunks(
    dataset: ScenarioGraphDataset,
    *,
    batcher: AdaptiveBatcher,
    order: np.ndarray,
    training: bool,
    rng: np.random.Generator | None = None,
    pair_mode: str = "off",
) -> list[tuple[str, np.ndarray]]:
    """Same-feeder index chunks. Batch order is shuffled; indices inside a feeder stay grouped."""

    if order.shape != (len(dataset),):
        raise ValueError(f"order length {order.size} != n_graphs {len(dataset)}")
    if pair_mode not in {"off", "same", "cross"} or (pair_mode != "off" and not training):
        raise ValueError("location pairing requires training and a valid pairing mode")
    grouped: dict[str, list[int]] = {}
    n_nodes_by_feeder: dict[str, int] = {}
    for position in order:
        index = int(position)
        feeder = dataset.feeder_of(index)
        grouped.setdefault(feeder, []).append(index)
        n_nodes_by_feeder[feeder] = dataset.n_nodes_of(index)
    chunks: list[tuple[str, np.ndarray]] = []
    for feeder, members in grouped.items():
        width = batcher.batch_size(feeder, n_nodes_by_feeder[feeder], training=training)
        if pair_mode != "off":
            chunks.extend(
                (feeder, chunk) for chunk in _location_pair_chunks(dataset, members, width, pair_mode, rng)
            )
            continue
        for start in range(0, len(members), width):
            chunk = np.asarray(members[start : start + width], dtype=np.int64)
            chunks.append((feeder, chunk))
    if rng is not None and len(chunks) > 1:
        permutation = rng.permutation(len(chunks))
        chunks = [chunks[int(index)] for index in permutation]
    return chunks


def _location_pair_chunks(
    dataset: ScenarioGraphDataset, members: list[int], width: int, mode: str,
    rng: np.random.Generator | None,
) -> list[np.ndarray]:
    """Shuffle whole positive pairs, retaining unpaired scenarios for CE."""
    if width == 1:
        return [np.asarray([index], dtype=np.int64) for index in members]
    by_location: dict[int, dict[str, list[int]]] = {}
    for index in members:
        feeder, fault, local = dataset.record(index)
        target = int(dataset.feeder_cache(feeder, fault).batch.targets[local])
        groups = by_location.setdefault(target, {})
        groups.setdefault(fault if mode == "cross" else "", []).append(index)

    units: list[list[int]] = []
    for groups in by_location.values():
        if mode == "cross":
            if len(groups) > 2:
                raise ValueError("cross-type study expects at most two training fault types")
            if len(groups) == 2:
                left, right = groups.values()
                paired = min(len(left), len(right))
                units.extend([[left[i], right[i]] for i in range(paired)])
                del left[:paired]
                del right[:paired]
            units.extend([index] for group in groups.values() for index in group)
        else:
            (group,) = groups.values()
            units.extend(group[i : i + 2] for i in range(0, len(group), 2))

    if rng is not None:
        units = [units[i] for i in rng.permutation(len(units))]
    chunks = []
    pending: list[int] = []
    for unit in units:
        if len(pending) + len(unit) > width:
            chunks.append(np.asarray(pending, dtype=np.int64))
            pending = []
        pending.extend(unit)
    if pending:
        chunks.append(np.asarray(pending, dtype=np.int64))
    return chunks
