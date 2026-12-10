"""Lazy PyG graphs: one ScenarioBatch per feeder, one Data per __getitem__."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from data.filters import drop_lll_copies_of_llg
from data.graphs import FeederGraph, load_feeder_graph
from data.loaders import ScenarioBatch, load_scenario_batch
from data.splits import SplitSpec
from training.graphs_pyg import edge_index_from_undirected, scenario_to_data


@dataclass(frozen=True)
class FeederCache:
    """In-memory tensors and topology for one feeder × fault type."""

    batch: ScenarioBatch
    graph: FeederGraph
    edge_index: torch.Tensor


class ScenarioGraphDataset(Dataset[Data]):
    """Index into cached feeder tensors instead of materializing every Data."""

    def __init__(
        self,
        data_root: Path,
        spec: SplitSpec,
        *,
        role: str,
        max_nodes: int | None = None,
        cap: int | None = None,
        drop_lll_twins: bool = True,
    ) -> None:
        if role not in {"train", "test"}:
            raise ValueError(f"role must be train or test, got {role!r}")
        feeders = spec.train_feeders if role == "train" else spec.test_feeders
        if "DISCOp21" in spec.train_feeders:
            raise ValueError("DISCOp21 must not appear in train_feeders")
        self._max_nodes = max_nodes
        self._caches: dict[tuple[str, str], FeederCache] = {}
        self._index: list[tuple[str, str, int]] = []
        remaining = cap
        self.dropped_twins: dict[str, int] = {}
        for feeder in feeders:
            topology = None
            edge_index = None
            for fault_type in spec.fault_types_for(role):
                if remaining is not None and remaining <= 0:
                    break
                batch = load_scenario_batch(data_root, feeder, fault_type)
                keep = np.arange(batch.n_scenarios)
                if drop_lll_twins and fault_type == "LLL":
                    # protocol filter drop_epri_ckt5_llg_lll_twins: LLL rows that are exact copies of LLG rows
                    # (878 on EPRIckt5 in the audit) would put LLG data into an "LLL" training set.
                    mask = drop_lll_copies_of_llg(load_scenario_batch(data_root, feeder, "LLG"), batch)
                    keep = np.flatnonzero(mask.keep)
                    self.dropped_twins[feeder] = mask.n_dropped
                if topology is None:
                    topology = load_feeder_graph(data_root, feeder)
                    edge_index = edge_index_from_undirected(topology.adjacency_undirected)
                if max_nodes is not None and topology.n_nodes > max_nodes:
                    raise ValueError(
                        f"{feeder} n_nodes {topology.n_nodes} exceeds max_nodes {max_nodes}"
                    )
                n_take = keep.size if remaining is None else min(remaining, keep.size)
                cache_key = (feeder, fault_type)
                self._caches[cache_key] = FeederCache(
                    batch=batch,
                    graph=topology,
                    edge_index=edge_index,
                )
                for local_index in keep[:n_take]:
                    self._index.append((feeder, fault_type, int(local_index)))
                if remaining is not None:
                    remaining -= n_take
        if not self._index:
            raise ValueError(f"no scenarios loaded for split {spec.name} role {role}")

    @classmethod
    def from_parts(
        cls,
        caches: dict[tuple[str, str], FeederCache],
        index: list[tuple[str, str, int]],
        *,
        max_nodes: int | None = None,
    ) -> ScenarioGraphDataset:
        """Build a dataset from already-loaded feeder caches (tests and later splits)."""

        if not index:
            raise ValueError("no scenarios loaded")
        dataset = object.__new__(cls)
        dataset._max_nodes = max_nodes
        dataset._caches = caches
        dataset._index = list(index)
        return dataset

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> Data:
        feeder, fault_type, local_index = self._index[index]
        cache = self._caches[(feeder, fault_type)]
        return scenario_to_data(
            cache.batch.features[local_index],
            int(cache.batch.targets[local_index]),
            cache.edge_index,
            feeder=feeder,
            fault_type=fault_type,
            max_nodes=self._max_nodes,
        )

    def hops_by_feeder(self) -> dict[str, np.ndarray]:
        """BFS hop matrices keyed by feeder name."""

        return {feeder: cache.graph.hops for (feeder, _fault), cache in self._caches.items()}

    def diameter_by_feeder(self) -> dict[str, int]:
        """Feeder diameters keyed by feeder name."""

        return {feeder: cache.graph.diameter for (feeder, _fault), cache in self._caches.items()}

    def feeders(self) -> set[str]:
        """Feeder names present in this dataset."""

        return {feeder for feeder, _fault, _index in self._index}

    def record(self, index: int) -> tuple[str, str, int]:
        """(feeder, fault_type, local_index) for a global scenario index."""

        return self._index[int(index)]

    def feeder_of(self, index: int) -> str:
        """Feeder name for a global scenario index."""

        return self.record(index)[0]

    def n_nodes_of(self, index: int) -> int:
        """Node count for the feeder at a global scenario index."""

        feeder, fault_type, _local = self.record(index)
        return int(self._caches[(feeder, fault_type)].graph.n_nodes)

    def node_rows(self, index: int) -> tuple[np.ndarray, int, str]:
        """Raw [n_nodes, channels] row, target index, and feeder name."""

        feeder, fault_type, local_index = self._index[index]
        cache = self._caches[(feeder, fault_type)]
        return cache.batch.features[local_index], int(cache.batch.targets[local_index]), feeder

    def feeder_cache(self, feeder: str, fault_type: str) -> FeederCache:
        """Cached tensors for one feeder × fault type."""

        try:
            return self._caches[(feeder, fault_type)]
        except KeyError as exc:
            raise KeyError(f"no cache for {(feeder, fault_type)}") from exc

    def grouped_local_indices(self) -> dict[tuple[str, str], np.ndarray]:
        """Local scenario indices grouped by (feeder, fault_type)."""

        grouped: dict[tuple[str, str], list[int]] = {}
        for feeder, fault_type, local_index in self._index:
            grouped.setdefault((feeder, fault_type), []).append(local_index)
        return {key: np.asarray(values, dtype=np.int64) for key, values in grouped.items()}

    def with_shuffled_targets(self, seed: int) -> ScenarioGraphDataset:
        """Negative control: permute the fault labels among the scenarios of each (feeder, fault type).

        Features, graphs and the label multiset per (feeder, fault type) are unchanged, so only the link between a
        scenario's measurements and its label is destroyed. Only scenarios that are in this dataset take part. The source
        arrays are copied, never modified.
        """

        groups = self.grouped_local_indices()
        caches: dict[tuple[str, str], FeederCache] = {}
        for order, (key, cache) in enumerate(sorted(self._caches.items())):
            targets = np.array(cache.batch.targets, copy=True)
            local = groups.get(key)
            if local is not None and local.size > 1:
                permuted = np.random.default_rng([int(seed), order]).permutation(local)
                targets[local] = targets[permuted]
            caches[key] = replace(cache, batch=replace(cache.batch, targets=targets))
        return ScenarioGraphDataset.from_parts(caches, list(self._index), max_nodes=self._max_nodes)

    def with_signal_removed(self, n_electrical_channels: int = 8) -> ScenarioGraphDataset:
        """Structure-only control: set the electrical channels to zero, keep node type, graph and labels.

        With the measurements gone, a model can only use node types and the topology. The source arrays are copied,
        never modified.
        """

        caches: dict[tuple[str, str], FeederCache] = {}
        for key, cache in self._caches.items():
            features = np.array(cache.batch.features, copy=True)
            features[..., :n_electrical_channels] = 0.0
            caches[key] = replace(cache, batch=replace(cache.batch, features=features))
        return ScenarioGraphDataset.from_parts(caches, list(self._index), max_nodes=self._max_nodes)

    def with_node_types(self, node_types: dict[str, np.ndarray]) -> ScenarioGraphDataset:
        """Sensitivity check: replace the node-type channel of the listed feeders by the given vector.

        ``node_types`` maps a feeder name to a vector with one type code per node. Other feeders are unchanged. The
        source arrays are copied, never modified.
        """

        caches: dict[tuple[str, str], FeederCache] = {}
        for key, cache in self._caches.items():
            vector = node_types.get(key[0])
            if vector is None:
                caches[key] = cache
                continue
            features = np.array(cache.batch.features, copy=True)
            features[..., -1] = np.asarray(vector, dtype=features.dtype)[None, :]
            caches[key] = replace(cache, batch=replace(cache.batch, features=features))
        return ScenarioGraphDataset.from_parts(caches, list(self._index), max_nodes=self._max_nodes)

    def subset(self, indices: np.ndarray) -> ScenarioGraphDataset:
        """View of selected scenario positions, sharing feeder caches."""

        chosen = [self._index[int(position)] for position in np.asarray(indices, dtype=np.int64)]
        if not chosen:
            raise ValueError("subset indices are empty")
        return ScenarioGraphDataset.from_parts(self._caches, chosen, max_nodes=self._max_nodes)


VAL_SPLITS = ("scenario", "location", "feeder")


def _location_val_positions(dataset: ScenarioGraphDataset, fraction: float, seed: int) -> np.ndarray:
    """Global positions of every scenario whose fault node is in a held-out set of locations.

    Locations are drawn per (feeder, fault type), so each training feeder keeps most of its locations and the model is
    validated on fault nodes it never saw as targets. A location is the fault node index; all scenarios at that node
    go to the same side, so a model that memorises "this pattern -> this node" cannot score on val by recall.
    """

    targets_by_position: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for position in range(len(dataset)):
        feeder, fault_type, local_index = dataset.record(position)
        target = int(dataset.feeder_cache(feeder, fault_type).batch.targets[local_index])
        targets_by_position.setdefault((feeder, fault_type), []).append((position, target))
    chosen: list[int] = []
    for order, key in enumerate(sorted(targets_by_position)):
        rows = targets_by_position[key]
        locations = np.unique([target for _position, target in rows])
        if locations.size < 2:
            raise ValueError(f"location split needs >= 2 fault locations in {key}, got {locations.size}")
        rng = np.random.default_rng([int(seed), order])
        n_held = min(locations.size - 1, max(1, int(round(locations.size * fraction))))
        held = set(int(item) for item in rng.permutation(locations)[:n_held])
        chosen.extend(position for position, target in rows if target in held)
    return np.asarray(sorted(chosen), dtype=np.int64)


def split_train_val(
    dataset: ScenarioGraphDataset,
    *,
    fraction: float,
    seed: int,
    forbidden_feeders: tuple[str, ...] = ("DISCOp21",),
    mode: str = "scenario",
    val_feeders: tuple[str, ...] = (),
) -> tuple[ScenarioGraphDataset, ScenarioGraphDataset]:
    """Train/val split of the training pool. Test feeders are forbidden on both sides.

    mode="scenario": random 80/20 over scenarios (the original split; same fault nodes on both sides).
    mode="location": hold out a fraction of fault locations per (feeder, fault type); see _location_val_positions.
    mode="feeder": hold out whole training feeders (`val_feeders`) as an unseen-feeder val set; `fraction` unused.
    """

    if mode not in VAL_SPLITS:
        raise ValueError(f"unknown val split mode {mode!r}; expected one of {VAL_SPLITS}")
    if mode != "feeder" and not 0.0 < fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    blocked = set(forbidden_feeders)
    leaked = dataset.feeders() & blocked
    if leaked:
        raise ValueError(f"test feeders leaked into train/val pool: {sorted(leaked)}")
    n_graphs = len(dataset)
    if mode == "scenario":
        n_val = int(round(n_graphs * fraction))
        rng = np.random.default_rng(seed)
        order = rng.permutation(n_graphs)
        val_positions, fit_positions = order[:n_val], order[n_val:]
    else:
        if mode == "location":
            val_positions = _location_val_positions(dataset, fraction, seed)
        else:
            if not val_feeders:
                raise ValueError("val_split feeder requires val_feeders")
            missing = set(val_feeders) - dataset.feeders()
            if missing:
                raise ValueError(f"val_feeders not in the training pool: {sorted(missing)}")
            held = set(val_feeders)
            val_positions = np.asarray(
                [position for position in range(n_graphs) if dataset.feeder_of(position) in held], dtype=np.int64
            )
        mask = np.ones(n_graphs, dtype=bool)
        mask[val_positions] = False
        fit_positions = np.flatnonzero(mask)
    n_val = int(len(val_positions))
    if n_val < 1 or n_val >= n_graphs:
        raise ValueError(f"val split {n_val} is empty or the whole set (n={n_graphs})")
    val_data = dataset.subset(val_positions)
    train_data = dataset.subset(fit_positions)
    if mode == "location":
        fit_targets = {
            (feeder, fault, int(train_data.feeder_cache(feeder, fault).batch.targets[local]))
            for feeder, fault, local in (train_data.record(i) for i in range(len(train_data)))
        }
        val_targets = {
            (feeder, fault, int(val_data.feeder_cache(feeder, fault).batch.targets[local]))
            for feeder, fault, local in (val_data.record(i) for i in range(len(val_data)))
        }
        if fit_targets & val_targets:
            raise AssertionError("location split: a fault location appears on both sides")
    if mode == "feeder" and train_data.feeders() & val_data.feeders():
        raise AssertionError("feeder split: a feeder appears on both sides")
    leaked_parts = (train_data.feeders() | val_data.feeders()) & blocked
    if leaked_parts:
        raise ValueError(f"test feeders leaked into train/val subset: {sorted(leaked_parts)}")
    return train_data, val_data

