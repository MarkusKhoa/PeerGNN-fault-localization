"""Load-time sensitivity filters. Never overwrite source `.pt` files."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data.loaders import ScenarioBatch
from inspection.integrity import hash_bytes, tensor_content_hash


@dataclass(frozen=True)
class FilterResult:
    """Boolean keep mask and how many rows were dropped."""

    keep: np.ndarray
    n_dropped: int
    reason: str


def bus_only_mask(batch: ScenarioBatch, *, bus_type: int = 0, type_channel: int = 8) -> FilterResult:
    """Keep scenarios whose target node type is Bus."""

    types = batch.features[np.arange(batch.n_scenarios), batch.targets, type_channel]
    keep = np.round(types) == bus_type
    return FilterResult(keep=keep, n_dropped=int(np.size(keep) - np.count_nonzero(keep)), reason="bus_only")


def complete_sample_hash(features_row: np.ndarray, target: int, feeder_index: int) -> str:
    """Hash of (x, t, i) used to detect exact twins."""

    content = tensor_content_hash(np.ascontiguousarray(features_row))
    return hash_bytes(f"{content}|{int(target)}|{int(feeder_index)}".encode())


def drop_lll_copies_of_llg(llg: ScenarioBatch, lll: ScenarioBatch) -> FilterResult:
    """Keep LLL rows that are not exact (x,t,i) copies of an LLG row."""

    if llg.feeder != lll.feeder:
        raise ValueError("LLG and LLL batches must be the same feeder")
    llg_hashes = {
        complete_sample_hash(llg.features[index], int(llg.targets[index]), int(llg.feeder_index[index]))
        for index in range(llg.n_scenarios)
    }
    keep = np.ones(lll.n_scenarios, dtype=bool)
    for index in range(lll.n_scenarios):
        row_hash = complete_sample_hash(
            lll.features[index],
            int(lll.targets[index]),
            int(lll.feeder_index[index]),
        )
        if row_hash in llg_hashes:
            keep[index] = False
    return FilterResult(
        keep=keep,
        n_dropped=int(np.size(keep) - np.count_nonzero(keep)),
        reason="epri_ckt5_llg_lll_twins",
    )


def ieee37_type_vectors_permuted(slg_types: np.ndarray, other_types: np.ndarray) -> bool:
    """True when IEEE37 node-type codes differ between SLG and another fault file."""

    slg = np.asarray(slg_types).ravel()
    other = np.asarray(other_types).ravel()
    if slg.shape != other.shape:
        raise ValueError("type vectors must have the same length")
    return bool(np.any(slg != other))
