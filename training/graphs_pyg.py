"""Convert Chen tensors plus undirected A into PyG Data graphs."""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from data.graphs import as_undirected_binary
from data.loaders import ScenarioBatch


def edge_index_from_undirected(adjacency: np.ndarray) -> torch.Tensor:
    """COO edge_index from a square adjacency after symmetrizing A."""

    binary = as_undirected_binary(adjacency)
    rows, cols = np.nonzero(binary)
    stacked = np.stack([rows.astype(np.int64), cols.astype(np.int64)], axis=0)
    return torch.from_numpy(stacked)


def scenario_to_data(
    features_row: np.ndarray,
    target: int,
    edge_index: torch.Tensor,
    *,
    feeder: str,
    fault_type: str,
    max_nodes: int | None = None,
) -> Data:
    """One scenario as a PyG graph. Output head is per-node, not a shared class id."""

    array = np.asarray(features_row)
    if array.ndim != 2:
        raise ValueError(f"features_row must be [nodes, channels], got {array.shape}")
    n_nodes = int(array.shape[0])
    if max_nodes is not None and n_nodes > max_nodes:
        raise ValueError(f"{feeder} n_nodes {n_nodes} exceeds max_nodes {max_nodes}")
    if target < 0 or target >= n_nodes:
        raise ValueError(f"target {target} out of range for n_nodes {n_nodes}")
    return Data(
        x=torch.as_tensor(array, dtype=torch.float32),
        edge_index=edge_index,
        y=torch.tensor(int(target), dtype=torch.long),
        feeder=feeder,
        fault_type=fault_type,
        n_nodes=n_nodes,
    )


def batch_to_data_list(
    batch: ScenarioBatch,
    adjacency: np.ndarray,
    *,
    max_nodes: int | None = None,
    limit: int | None = None,
) -> list[Data]:
    """Convert a ScenarioBatch into at most `limit` PyG graphs."""

    if max_nodes is not None and batch.n_nodes > max_nodes:
        raise ValueError(f"{batch.feeder} n_nodes {batch.n_nodes} exceeds max_nodes {max_nodes}")
    if adjacency.shape[0] != batch.n_nodes:
        raise ValueError(
            f"adjacency n_nodes {adjacency.shape[0]} != feature n_nodes {batch.n_nodes}"
        )
    edge_index = edge_index_from_undirected(adjacency)
    n_take = batch.n_scenarios if limit is None else min(int(limit), batch.n_scenarios)
    graphs: list[Data] = []
    for index in range(n_take):
        graphs.append(
            scenario_to_data(
                batch.features[index],
                int(batch.targets[index]),
                edge_index,
                feeder=batch.feeder,
                fault_type=batch.fault_type,
                max_nodes=max_nodes,
            )
        )
    return graphs
