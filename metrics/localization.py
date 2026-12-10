"""Node-level localization scores used by the Chen protocol."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULT_TOP_K = (1, 3, 5)
DEFAULT_COVERAGE_RADII = (1, 2, 3, 5)
_PROBABILITY_TOLERANCE = 1e-5


@dataclass(frozen=True)
class LocalizationScores:
    """Mean localization scores over a batch of scenarios."""

    n_scenarios: int
    top1: float
    top3: float
    top5: float
    f1_weighted: float
    bbe_hops: float
    bbe_norm: float
    wbe_hops: float
    wbe_norm: float
    coverage_at_r: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.n_scenarios < 1:
            raise ValueError("n_scenarios must be >= 1")


def softmax(scores: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along `axis`."""

    array = np.asarray(scores, dtype=np.float64)
    shifted = array - np.max(array, axis=axis, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / np.sum(exponential, axis=axis, keepdims=True)


def weighted_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Support-weighted mean of per-class F1 (sklearn `average='weighted'`)."""

    true_labels = np.asarray(y_true, dtype=np.int64).ravel()
    pred_labels = np.asarray(y_pred, dtype=np.int64).ravel()
    if true_labels.size == 0:
        raise ValueError("y_true is empty")
    if true_labels.shape != pred_labels.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    labels = np.unique(np.concatenate([true_labels, pred_labels]))
    f1_values: list[float] = []
    supports: list[int] = []
    for label in labels:
        support = int(np.sum(true_labels == label))
        if support == 0:
            continue
        true_positive = int(np.sum((pred_labels == label) & (true_labels == label)))
        predicted_positive = int(np.sum(pred_labels == label))
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / support
        if precision + recall == 0.0:
            class_f1 = 0.0
        else:
            class_f1 = 2.0 * precision * recall / (precision + recall)
        f1_values.append(class_f1)
        supports.append(support)
    return float(np.average(f1_values, weights=supports))


def _as_probabilities(scores: np.ndarray, from_logits: bool) -> np.ndarray:
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"scores must be 2-D [n_scenarios, n_nodes], got {array.shape}")
    if from_logits:
        probabilities = softmax(array, axis=1)
    else:
        probabilities = array
        row_sums = probabilities.sum(axis=1)
        if np.any(np.abs(row_sums - 1.0) > _PROBABILITY_TOLERANCE):
            raise ValueError("probability rows must sum to 1 when from_logits=False")
        if np.any(probabilities < -_PROBABILITY_TOLERANCE):
            raise ValueError("probabilities must be non-negative")
    return probabilities


def best_guess_hops(predictions: np.ndarray, targets: np.ndarray, hops: np.ndarray) -> np.ndarray:
    """Per-scenario BFS hop error of each highest-scoring prediction."""
    distances = hops[predictions, targets]
    if np.any(distances < 0):
        raise ValueError("hop distance from argmax to target is undefined")
    return distances


def score_batch(
    scores: np.ndarray,
    y_true: np.ndarray,
    hops: np.ndarray,
    diameter: int,
    *,
    from_logits: bool = True,
    top_k: tuple[int, ...] = DEFAULT_TOP_K,
    coverage_radii: tuple[int, ...] = DEFAULT_COVERAGE_RADII,
) -> LocalizationScores:
    """Score a batch of node-level predictions against hop distance on A.

    `hops[u, v]` is BFS hop distance on the undirected adjacency. `diameter`
    is the longest finite hop on that feeder (used for *_norm).
    """

    if diameter < 1:
        raise ValueError("diameter must be >= 1")
    targets = np.asarray(y_true, dtype=np.int64).ravel()
    probabilities = _as_probabilities(scores, from_logits)
    n_scenarios, n_nodes = probabilities.shape
    if targets.size != n_scenarios:
        raise ValueError("y_true length must match scores rows")
    hop_matrix = np.asarray(hops)
    if hop_matrix.shape != (n_nodes, n_nodes):
        raise ValueError("hops must be square with side equal to n_nodes")
    if np.any((targets < 0) | (targets >= n_nodes)):
        raise ValueError("y_true contains an out-of-range node index")

    argmax = np.argmax(probabilities, axis=1)
    bbe_hops = best_guess_hops(argmax, targets, hop_matrix).astype(np.float64)
    wbe_hops = np.empty(n_scenarios, dtype=np.float64)
    for row_index in range(n_scenarios):
        distances = hop_matrix[:, int(targets[row_index])].astype(np.float64)
        if np.any(distances < 0):
            raise ValueError("hop distance contains disconnected pairs")
        wbe_hops[row_index] = float(probabilities[row_index] @ distances)

    ranked = np.argsort(-probabilities, axis=1)
    top_rates: dict[int, float] = {}
    for k in top_k:
        if k < 1:
            raise ValueError("top_k values must be >= 1")
        hits = np.any(ranked[:, :k] == targets[:, None], axis=1)
        top_rates[k] = float(np.mean(hits))

    coverage = {
        radius: float(np.mean(bbe_hops <= radius))
        for radius in coverage_radii
        if radius >= 0
    }

    return LocalizationScores(
        n_scenarios=n_scenarios,
        top1=top_rates.get(1, float(np.mean(argmax == targets))),
        top3=top_rates.get(3, float("nan")),
        top5=top_rates.get(5, float("nan")),
        f1_weighted=weighted_f1(targets, argmax),
        bbe_hops=float(np.mean(bbe_hops)),
        bbe_norm=float(np.mean(bbe_hops) / diameter),
        wbe_hops=float(np.mean(wbe_hops)),
        wbe_norm=float(np.mean(wbe_hops) / diameter),
        coverage_at_r=coverage,
    )
