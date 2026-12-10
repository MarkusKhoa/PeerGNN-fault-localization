"""Undirected feeder graphs and BFS hop distances on A (never published D)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data.paths import adjacency_relative, distance_relative, resolve_release_file
from inspection.integrity import adjacency_list


@dataclass(frozen=True)
class FeederGraph:
    """One feeder topology with hops computed from undirected A."""

    name: str
    n_nodes: int
    adjacency_undirected: np.ndarray
    hops: np.ndarray
    diameter: int

    def __post_init__(self) -> None:
        if self.n_nodes < 1:
            raise ValueError("n_nodes must be >= 1")
        if self.diameter < 0:
            raise ValueError("diameter must be >= 0")
        if self.hops.shape != (self.n_nodes, self.n_nodes):
            raise ValueError("hops shape must be [n_nodes, n_nodes]")


def load_adjacency_matrix(path: Path) -> np.ndarray:
    """Load a `.pt` adjacency tensor as a numpy array."""

    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise OSError(f"Failed to read adjacency {path}") from exc
    if not torch.is_tensor(obj):
        raise TypeError(f"{path} is {type(obj)}, expected Tensor")
    return obj.detach().cpu().numpy()


def as_undirected_binary(adjacency: np.ndarray) -> np.ndarray:
    """Symmetrize A and drop self-loops (Chen Table 4 default)."""

    matrix = np.asarray(adjacency)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"adjacency must be square, got {matrix.shape}")
    binary = np.logical_or(matrix != 0, matrix.T != 0)
    np.fill_diagonal(binary, False)
    return binary.astype(np.uint8)


def all_pairs_hops(undirected_binary: np.ndarray) -> np.ndarray:
    """BFS hop matrix. Disconnected pairs are -1."""

    adj_list = adjacency_list(undirected_binary != 0)
    n_nodes = len(adj_list)
    hops = np.full((n_nodes, n_nodes), -1, dtype=np.int32)
    for source in range(n_nodes):
        hops[source, source] = 0
        queue: deque[int] = deque([source])
        while queue:
            node = queue.popleft()
            for neighbor in adj_list[node]:
                neighbor_index = int(neighbor)
                if hops[source, neighbor_index] >= 0:
                    continue
                hops[source, neighbor_index] = hops[source, node] + 1
                queue.append(neighbor_index)
    return hops


def diameter_from_hops(hops: np.ndarray) -> int:
    """Longest finite hop. Raises if the graph is empty or fully disconnected."""

    finite = hops[hops >= 0]
    if finite.size == 0:
        raise ValueError("no finite hops; graph is empty")
    return int(finite.max())


def load_feeder_graph(data_root: Path, feeder: str) -> FeederGraph:
    """Load A, symmetrize, and compute BFS hops. Does not read published D."""

    adj_path = resolve_release_file(data_root, adjacency_relative(feeder))
    adjacency = load_adjacency_matrix(adj_path)
    undirected = as_undirected_binary(adjacency)
    hops = all_pairs_hops(undirected)
    return FeederGraph(
        name=feeder,
        n_nodes=int(undirected.shape[0]),
        adjacency_undirected=undirected,
        hops=hops,
        diameter=diameter_from_hops(hops),
    )


def published_distance_disagrees_with_hops(
    data_root: Path,
    feeder: str,
    hops: np.ndarray,
    *,
    atol: float = 1e-5,
) -> bool:
    """True when published D is not hop(A). Used as an EPRI-style check."""

    dist_path = resolve_release_file(data_root, distance_relative(feeder))
    published = load_adjacency_matrix(dist_path)
    if published.shape != hops.shape:
        return True
    finite = hops >= 0
    return bool(np.any(np.abs(published[finite] - hops[finite]) > atol))


def save_hop_matrix(path: Path, hops: np.ndarray) -> None:
    """Write hops under a protocol report directory, never under Datasets/."""

    resolved = path.expanduser().resolve()
    if "Datasets" in resolved.parts:
        raise ValueError(f"refusing to write hop matrix under Datasets: {resolved}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, hops=hops)
