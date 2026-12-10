"""Train/eval loop using locked localization metrics. Same-feeder mini-batches when a batcher is supplied."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data

from metrics.localization import LocalizationScores, score_batch
from training.batching import AdaptiveBatcher, feeder_chunks, stack_same_feeder
from training.dataset import ScenarioGraphDataset


class DatasetLike(Protocol):
    """len + getitem, covering both a list of Data and ScenarioGraphDataset."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Data: ...


def require_positive_batch_size(batch_size: int) -> None:
    """Mixed-size PyG Batch remains forbidden; same-feeder B >= 1 is allowed."""

    if batch_size < 1:
        raise ValueError("batch_size_scenarios must be >= 1")


def require_single_scenario_batch(batch_size: int) -> None:
    """Deprecated alias: same-feeder mini-batches are allowed."""

    require_positive_batch_size(batch_size)


def _cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _clear_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _encode(model: nn.Module, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    encode = getattr(model, "encode", None)
    if callable(encode):
        return encode(features, edge_index)
    if features.dim() != 2:
        raise TypeError(f"{type(model).__name__} has no encode() for batched features")
    graph = Data(x=features, edge_index=edge_index)
    return model(graph)


def _run_chunk(
    model: nn.Module,
    dataset: ScenarioGraphDataset,
    indices: np.ndarray,
    device: torch.device,
    batcher: AdaptiveBatcher,
    criterion: nn.Module,
    *,
    training: bool,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, int]:
    """Train or eval one same-feeder index array, splitting further after OOM."""

    queue = [np.asarray(indices, dtype=np.int64)]
    total = 0.0
    n_graphs = 0
    while queue:
        chunk = queue.pop(0)
        feeder = dataset.feeder_of(int(chunk[0]))
        n_nodes = dataset.n_nodes_of(int(chunk[0]))
        width = batcher.batch_size(feeder, n_nodes, training=training)
        if chunk.size > width:
            for start in range(0, int(chunk.size), width):
                queue.append(chunk[start : start + width])
            continue
        try:
            features, targets, edge_index, _, _ = stack_same_feeder(dataset, chunk, device)
            if training and getattr(model, "has_training_loss", False):
                # Model-owned extras (augmentation, alignment); `loss` stays the plain CE for logging.
                extra = {}
                if getattr(model, "pair_mode", "off") == "cross":
                    faults = [dataset.record(int(index))[1] for index in chunk]
                    extra["fault_types"] = torch.tensor(
                        [fault != faults[0] for fault in faults], device=targets.device
                    )
                objective, loss = model.training_loss(features, edge_index, targets, feeder, criterion, **extra)
            else:
                logits = _encode(model, features, edge_index)
                loss = criterion(logits, targets)
                objective = loss
            if training:
                if optimizer is None:
                    raise ValueError("optimizer is required when training")
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
            total += float(loss.item()) * int(chunk.size)
            n_graphs += int(chunk.size)
        except Exception as exc:
            if not _cuda_oom(exc):
                raise
            _clear_cuda()
            batcher.halve(feeder, n_nodes, training=training)
            queue.insert(0, chunk)
    return total, n_graphs


def _forward_chunk(
    model: nn.Module,
    dataset: ScenarioGraphDataset,
    indices: np.ndarray,
    device: torch.device,
    batcher: AdaptiveBatcher,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Eval forward for one same-feeder index array, splitting further after OOM."""

    queue = [np.asarray(indices, dtype=np.int64)]
    logit_rows: list[np.ndarray] = []
    target_rows: list[int] = []
    feeder_name = dataset.feeder_of(int(indices[0]))
    while queue:
        chunk = queue.pop(0)
        feeder = dataset.feeder_of(int(chunk[0]))
        n_nodes = dataset.n_nodes_of(int(chunk[0]))
        width = batcher.batch_size(feeder, n_nodes, training=False)
        if chunk.size > width:
            for start in range(0, int(chunk.size), width):
                queue.append(chunk[start : start + width])
            continue
        try:
            features, targets, edge_index, feeder, _ = stack_same_feeder(dataset, chunk, device)
            logits_np = np.asarray(_encode(model, features, edge_index).detach().cpu().numpy(), dtype=np.float64)
            if logits_np.ndim == 1:
                logits_np = logits_np[None, :]
            logit_rows.extend(logits_np)
            target_rows.extend(int(item) for item in targets.detach().cpu().numpy().tolist())
            feeder_name = feeder
        except Exception as exc:
            if not _cuda_oom(exc):
                raise
            _clear_cuda()
            batcher.halve(feeder, n_nodes, training=False)
            queue.insert(0, chunk)
    return np.stack(logit_rows, axis=0), np.asarray(target_rows, dtype=np.int64), feeder_name


def train_one_epoch(
    model: nn.Module,
    graphs: list[Data] | DatasetLike,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    order: np.ndarray | None = None,
    log_every: int | None = None,
    logger: logging.Logger | None = None,
    batcher: AdaptiveBatcher | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Mean cross-entropy over one epoch. Same-feeder batches when `batcher` is set."""

    n_graphs = len(graphs)
    if n_graphs < 1:
        raise ValueError("no training graphs")
    indices = np.arange(n_graphs) if order is None else np.asarray(order, dtype=np.int64)
    if indices.shape != (n_graphs,):
        raise ValueError(f"order length {indices.size} != n_graphs {n_graphs}")
    model.train()
    criterion = nn.CrossEntropyLoss()
    if batcher is not None:
        if not isinstance(graphs, ScenarioGraphDataset):
            raise TypeError("batched training requires ScenarioGraphDataset")
        chunks = feeder_chunks(
            graphs, batcher=batcher, order=indices, training=True, rng=rng,
            pair_mode=getattr(model, "pair_mode", "off"),
        )
        total = 0.0
        seen = 0
        for step, (_feeder, chunk) in enumerate(chunks, start=1):
            chunk_loss, chunk_n = _run_chunk(
                model, graphs, chunk, device, batcher, criterion, training=True, optimizer=optimizer
            )
            total += chunk_loss
            seen += chunk_n
            if log_every is not None and logger is not None and step % log_every == 0:
                logger.info("step=%s/%s running_loss=%.4f", step, len(chunks), total / max(seen, 1))
        if seen != n_graphs:
            raise RuntimeError(f"trained {seen} graphs, expected {n_graphs}")
        return total / n_graphs

    total = 0.0
    for step, index in enumerate(indices, start=1):
        graph = graphs[int(index)].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(graph)
        loss = criterion(logits.unsqueeze(0), graph.y.view(1))
        loss.backward()
        optimizer.step()
        total += float(loss.item())
        if log_every is not None and logger is not None and step % log_every == 0:
            logger.info("step=%s/%s running_loss=%.4f", step, n_graphs, total / step)
    return total / n_graphs


def mean_cross_entropy(
    model: nn.Module,
    graphs: list[Data] | DatasetLike,
    device: torch.device,
    *,
    batcher: AdaptiveBatcher | None = None,
) -> float:
    """Mean CE on a dataset. Used for val early stopping, never on the test feeder."""

    n_graphs = len(graphs)
    if n_graphs < 1:
        raise ValueError("no graphs for cross-entropy")
    model.eval()
    criterion = nn.CrossEntropyLoss()
    if batcher is not None:
        if not isinstance(graphs, ScenarioGraphDataset):
            raise TypeError("batched eval requires ScenarioGraphDataset")
        order = np.arange(n_graphs)
        chunks = feeder_chunks(graphs, batcher=batcher, order=order, training=False)
        total = 0.0
        seen = 0
        with torch.no_grad():
            for _feeder, chunk in chunks:
                chunk_loss, chunk_n = _run_chunk(
                    model, graphs, chunk, device, batcher, criterion, training=False, optimizer=None
                )
                total += chunk_loss
                seen += chunk_n
        if seen != n_graphs:
            raise RuntimeError(f"scored {seen} graphs, expected {n_graphs}")
        return total / n_graphs
    total = 0.0
    with torch.no_grad():
        for index in range(n_graphs):
            graph = graphs[index].to(device)
            logits = model(graph)
            loss = criterion(logits.unsqueeze(0), graph.y.view(1))
            total += float(loss.item())
    return total / n_graphs


def evaluate(
    model: nn.Module,
    graphs: list[Data] | DatasetLike,
    hops_by_feeder: dict[str, np.ndarray],
    diameter_by_feeder: dict[str, int],
    device: torch.device,
    *,
    batcher: AdaptiveBatcher | None = None,
) -> LocalizationScores:
    """Score graphs with BFS hops on A. Groups by feeder (variable n_nodes)."""

    if len(graphs) < 1:
        raise ValueError("no eval graphs")
    model.eval()
    logits_by_feeder: dict[str, list[np.ndarray]] = defaultdict(list)
    targets_by_feeder: dict[str, list[int]] = defaultdict(list)
    if batcher is not None:
        if not isinstance(graphs, ScenarioGraphDataset):
            raise TypeError("batched evaluate requires ScenarioGraphDataset")
        chunks = feeder_chunks(graphs, batcher=batcher, order=np.arange(len(graphs)), training=False)
        with torch.no_grad():
            for _feeder, chunk in chunks:
                logits, targets, feeder = _forward_chunk(model, graphs, chunk, device, batcher)
                for row, target in zip(logits, targets.tolist(), strict=True):
                    logits_by_feeder[feeder].append(np.asarray(row, dtype=np.float64))
                    targets_by_feeder[feeder].append(int(target))
    else:
        with torch.no_grad():
            for index in range(len(graphs)):
                graph = graphs[index].to(device)
                logits = model(graph).detach().cpu().numpy()
                feeder = str(graph.feeder)
                logits_by_feeder[feeder].append(logits)
                targets_by_feeder[feeder].append(int(graph.y.item()))

    parts: list[LocalizationScores] = []
    for feeder, logit_rows in logits_by_feeder.items():
        try:
            hops = hops_by_feeder[feeder]
            diameter = diameter_by_feeder[feeder]
        except KeyError as exc:
            raise KeyError(f"missing hops/diameter for feeder {feeder}") from exc
        scores = np.stack(logit_rows, axis=0)
        targets = np.asarray(targets_by_feeder[feeder], dtype=np.int64)
        parts.append(score_batch(scores, targets, hops, diameter, from_logits=True))
    return _weighted_mean_scores(parts)


SOURCE_NODE_TYPE = 4


def per_scenario_rows(
    model: nn.Module,
    dataset: ScenarioGraphDataset,
    hops_by_feeder: dict[str, np.ndarray],
    device: torch.device,
    *,
    batcher: AdaptiveBatcher,
) -> list[dict[str, float | int | str]]:
    """One row per scenario: where the model pointed, how far off, and what kind of node the truth was.

    Uses the same forward pass and hop distances as `evaluate`, so the rows aggregate to its scores.
    `true_depth` is the hop distance from the source node (type 4, else node 0) to the true node.
    """

    model.eval()
    rows: list[dict[str, float | int | str]] = []
    chunks = feeder_chunks(dataset, batcher=batcher, order=np.arange(len(dataset)), training=False)
    with torch.no_grad():
        for _feeder, chunk in chunks:
            logits, targets, feeder = _forward_chunk(model, dataset, chunk, device, batcher)
            hops = hops_by_feeder[feeder]
            for position, scenario in enumerate(np.asarray(chunk, dtype=np.int64)):
                _feeder_name, fault_type, local_index = dataset.record(int(scenario))
                types = dataset.feeder_cache(feeder, fault_type).batch.node_types.round().astype(np.int64)
                sources = np.flatnonzero(types == SOURCE_NODE_TYPE)
                root = int(sources[0]) if sources.size else 0
                row = np.asarray(logits[position], dtype=np.float64)
                target = int(targets[position])
                shifted = np.exp(row - row.max())
                probs = shifted / shifted.sum()
                predicted = int(row.argmax())
                rows.append(
                    {
                        "scenario": int(scenario),
                        "feeder": feeder,
                        "fault_type": fault_type,
                        "local_index": int(local_index),
                        "target": target,
                        "true_type": int(types[target]),
                        "true_depth": int(hops[root, target]),
                        "pred": predicted,
                        "pred_type": int(types[predicted]),
                        "rank_true": int(1 + (row > row[target]).sum()),
                        "hop_error": int(hops[predicted, target]),
                        "wbe_hops": float(probs @ hops[:, target]),
                        "p_true": float(probs[target]),
                        "top1": int(predicted == target),
                    }
                )
    return rows


def _weighted_mean_scores(parts: list[LocalizationScores]) -> LocalizationScores:
    total = sum(part.n_scenarios for part in parts)
    if total < 1:
        raise ValueError("empty localization parts")
    if len(parts) == 1:
        return parts[0]
    radii = sorted(parts[0].coverage_at_r)
    coverage = {
        radius: sum(part.coverage_at_r[radius] * part.n_scenarios for part in parts) / total
        for radius in radii
    }
    return LocalizationScores(
        n_scenarios=total,
        top1=sum(part.top1 * part.n_scenarios for part in parts) / total,
        top3=sum(part.top3 * part.n_scenarios for part in parts) / total,
        top5=sum(part.top5 * part.n_scenarios for part in parts) / total,
        f1_weighted=sum(part.f1_weighted * part.n_scenarios for part in parts) / total,
        bbe_hops=sum(part.bbe_hops * part.n_scenarios for part in parts) / total,
        bbe_norm=sum(part.bbe_norm * part.n_scenarios for part in parts) / total,
        wbe_hops=sum(part.wbe_hops * part.n_scenarios for part in parts) / total,
        wbe_norm=sum(part.wbe_norm * part.n_scenarios for part in parts) / total,
        coverage_at_r=coverage,
    )


@dataclass(frozen=True)
class SmokeResult:
    """Harness smoke outcome. Not a Chen Table 2 row."""

    n_params: int
    train_loss: float
    eval_scores: LocalizationScores
    device: str
    n_train: int
    n_eval: int
    epochs: int

    def __post_init__(self) -> None:
        if self.n_params < 1:
            raise ValueError("n_params must be >= 1")
        if self.n_train < 1 or self.n_eval < 1:
            raise ValueError("n_train and n_eval must be >= 1")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
