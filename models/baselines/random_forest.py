"""B0: per-node binary Random Forest. Not a flattened graph classifier."""

from __future__ import annotations

import gc

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from torch_geometric.data import Data

from training.dataset import ScenarioGraphDataset


class RandomForestScorer:
    """sklearn RF on 9-channel node rows; score is P(fault) per node."""

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        n_jobs: int = -1,
        random_state: int = 0,
        negative_ratio: int | None = None,
        class_weight: str | None = None,
        max_depth: int | None = None,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1")
        if max_depth is not None and max_depth < 1:
            raise ValueError("max_depth must be >= 1 or null")
        self.negative_ratio = negative_ratio
        self.n_train_rows = 0
        self.classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            n_jobs=n_jobs,
            random_state=random_state,
            class_weight=class_weight,
            max_depth=max_depth,
        )
        self._fitted = False

    def fit(self, dataset: ScenarioGraphDataset, rng: np.random.Generator) -> None:
        """Fit on node rows. `negative_ratio=None` keeps every node (Chen-RF)."""

        matrix, labels = stack_node_rows(dataset, rng, self.negative_ratio)
        if int(labels.sum()) < 1:
            raise ValueError("RF training set has no positive nodes")
        self.n_train_rows = int(matrix.shape[0])
        try:
            self.classifier.fit(matrix, labels)
        finally:
            del matrix, labels
            gc.collect()
        self._fitted = True

    def score(self, graph: Data) -> np.ndarray:
        """P(fault) for each node of one scenario graph."""

        if not self._fitted:
            raise RuntimeError("RandomForestScorer.score called before fit")
        nodes = graph.x.detach().cpu().numpy()
        probabilities = self.classifier.predict_proba(nodes)
        classes = list(self.classifier.classes_)
        try:
            positive_index = classes.index(1)
        except ValueError as exc:
            raise RuntimeError("RF classifier has no positive class") from exc
        return probabilities[:, positive_index]


def stack_node_rows(
    dataset: ScenarioGraphDataset,
    rng: np.random.Generator,
    negative_ratio: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build [n_rows, channels] and labels. All-nodes path is vectorized."""

    if negative_ratio is None:
        return _stack_all_nodes(dataset)
    features: list[np.ndarray] = []
    labels: list[int] = []
    for index in range(len(dataset)):
        row, target, feeder = dataset.node_rows(index)
        n_nodes = int(row.shape[0])
        features.append(row[target])
        labels.append(1)
        chosen = _negative_indices(n_nodes, target, feeder, negative_ratio, rng)
        for node in chosen:
            features.append(row[int(node)])
            labels.append(0)
    return np.stack(features, axis=0).astype(np.float32, copy=False), np.asarray(labels, dtype=np.int64)


def _stack_all_nodes(dataset: ScenarioGraphDataset) -> tuple[np.ndarray, np.ndarray]:
    """Write every selected node into one preallocated float32 matrix. No EPRI subsample."""

    grouped = dataset.grouped_local_indices()
    if not grouped:
        raise ValueError("no node rows to stack")
    n_channels: int | None = None
    total_rows = 0
    blocks: list[tuple[tuple[str, str], np.ndarray, int, int]] = []
    for key, local_indices in grouped.items():
        cache = dataset.feeder_cache(*key)
        n_scenarios = int(local_indices.size)
        n_nodes = int(cache.batch.features.shape[1])
        n_channels = int(cache.batch.features.shape[2])
        blocks.append((key, local_indices, n_scenarios, n_nodes))
        total_rows += n_scenarios * n_nodes
    if n_channels is None or total_rows < 1:
        raise ValueError("no node rows to stack")
    matrix = np.empty((total_rows, n_channels), dtype=np.float32)
    labels_out = np.empty(total_rows, dtype=np.int64)
    offset = 0
    for (feeder, fault_type), local_indices, n_scenarios, n_nodes in blocks:
        cache = dataset.feeder_cache(feeder, fault_type)
        n_rows = n_scenarios * n_nodes
        matrix[offset : offset + n_rows] = np.asarray(
            cache.batch.features[local_indices], dtype=np.float32
        ).reshape(n_rows, n_channels)
        targets = np.asarray(cache.batch.targets[local_indices], dtype=np.int64)
        block_labels = np.zeros((n_scenarios, n_nodes), dtype=np.int64)
        block_labels[np.arange(n_scenarios), targets] = 1
        labels_out[offset : offset + n_rows] = block_labels.reshape(-1)
        offset += n_rows
        del block_labels, targets
    return matrix, labels_out


def _negative_indices(
    n_nodes: int,
    target: int,
    feeder: str,
    negative_ratio: int | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample `negative_ratio` negatives on EPRI graphs; keep every other node otherwise."""

    negatives = np.asarray([node for node in range(n_nodes) if node != target], dtype=np.int64)
    epri = feeder.startswith("EPRI")
    if epri and negative_ratio is not None and negatives.size > negative_ratio:
        return rng.choice(negatives, size=negative_ratio, replace=False)
    return negatives
