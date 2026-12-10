"""Pure helpers for local fault-localization release inspection.

Moved from scripts/inspection_lib.py. Public names stay stable for the audit CLI.
"""

from __future__ import annotations

import hashlib
import json
import math
import zlib
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

DOCUMENTED_FEATURE_NAMES = [
    "fault_current_magnitude",
    "fault_current_angle",
    "fault_voltage_magnitude",
    "fault_voltage_angle",
    "prefault_current_magnitude",
    "prefault_current_angle",
    "prefault_voltage_magnitude",
    "prefault_voltage_angle",
    "categorical_node_type",
]

NODE_TYPE_MAP = {
    0: "Bus",
    1: "Energy meter",
    2: "Load",
    3: "Monitor",
    4: "Voltage source",
    5: "Transformer",
    6: "Capacitor control",
    7: "Capacitor",
    8: "Reactor",
    9: "Regulator control",
    10: "Fuse",
    11: "Generator",
    12: "Recloser",
}

ELECTRICAL_CHANNELS = list(range(8))
NODE_TYPE_CHANNEL = 8


@dataclass
class ResolvedFile:
    expected_relative: str
    actual_path: Path | None
    match_kind: str
    candidates_tried: list[str] = field(default_factory=list)


def as_path(value: str | Path) -> Path:
    return Path(value)


def discover_data_root(workspace: Path, candidates: Sequence[str]) -> Path | None:
    for rel in candidates:
        path = (workspace / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
        if (path / "Adjacency_Matrices").is_dir() and (path / "Feature_Matrices").is_dir():
            return path
    return None


def should_ignore(path: Path, ignore_substrings: Sequence[str]) -> bool:
    text = str(path)
    return any(token in text for token in ignore_substrings)


def iter_files(root: Path) -> Iterator[Path]:
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path


def relative_to(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def file_digest(path: Path, algo: str = "sha256", chunk_size: int = 1 << 20) -> str:
    hasher = hashlib.new(algo)
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def file_crc32(path: Path, chunk_size: int = 1 << 20) -> int:
    crc = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def integer_like(values: np.ndarray, atol: float = 1e-8) -> bool:
    arr = np.asarray(values)
    if arr.size == 0:
        return True
    if np.issubdtype(arr.dtype, np.integer):
        return True
    if not np.issubdtype(arr.dtype, np.floating):
        return False
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return True
    return bool(np.all(np.abs(finite - np.round(finite)) <= atol))


def to_int64(values: np.ndarray) -> np.ndarray:
    return np.asarray(values).round().astype(np.int64)


def undirected_edge_count(binary_adj: np.ndarray) -> int:
    if binary_adj.size == 0:
        return 0
    undirected = np.logical_or(binary_adj, binary_adj.T)
    return int(np.triu(undirected, 1).sum())


def analyze_graph(adj: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(adj)
    n = int(arr.shape[0]) if arr.ndim == 2 else 0
    result: dict[str, Any] = {
        "n_nodes": n,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "unique_values": sorted(map(float, np.unique(arr).tolist()))[:16],
        "n_unique_values": int(np.unique(arr).size),
        "symmetric": bool(arr.ndim == 2 and arr.shape[0] == arr.shape[1] and np.array_equal(arr, arr.T)),
        "n_nonzero": int(np.count_nonzero(arr)),
        "n_self_loops": int(np.count_nonzero(np.diag(arr))) if arr.ndim == 2 and arr.shape[0] == arr.shape[1] else None,
        "binary_01": bool(arr.size > 0 and np.all((arr == 0) | (arr == 1))),
    }
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        result.update(
            {
                "n_undirected_edges": None,
                "n_asymmetric_pairs": None,
                "n_connected_components": None,
                "is_connected": None,
                "e_equals_n_minus_1": None,
                "is_tree": None,
                "bidirectional_storage": None,
            }
        )
        return result

    binary = arr != 0
    np.fill_diagonal(binary, False)
    n_undirected = undirected_edge_count(binary)
    n_asymmetric = int(np.count_nonzero(binary != binary.T) // 2)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n_cc, _labels = connected_components(csr_matrix(np.logical_or(binary, binary.T).astype(np.uint8)), directed=False)
    is_connected = bool(n_cc == 1)
    e_eq = bool(n_undirected == n - 1) if n else False
    result.update(
        {
            "n_undirected_edges": n_undirected,
            "n_asymmetric_pairs": n_asymmetric,
            "n_connected_components": int(n_cc),
            "is_connected": is_connected,
            "e_equals_n_minus_1": e_eq,
            "is_tree": bool(is_connected and e_eq),
            "bidirectional_storage": bool(result["symmetric"] and n_asymmetric == 0 and result["n_nonzero"] == 2 * n_undirected),
        }
    )
    return result


def adjacency_list(binary_adj: np.ndarray) -> list[np.ndarray]:
    n = binary_adj.shape[0]
    undirected = np.logical_or(binary_adj, binary_adj.T)
    np.fill_diagonal(undirected, False)
    return [np.flatnonzero(undirected[i]) for i in range(n)]


def bfs_distance(adj_list: Sequence[np.ndarray], src: int, dst: int) -> int | None:
    if src == dst:
        return 0
    seen = {src}
    q = deque([(src, 0)])
    while q:
        node, dist = q.popleft()
        for nbr in adj_list[node]:
            nbr_i = int(nbr)
            if nbr_i in seen:
                continue
            if nbr_i == dst:
                return dist + 1
            seen.add(nbr_i)
            q.append((nbr_i, dist + 1))
    return None


def sampled_distance_checks(
    adj: np.ndarray,
    dist: np.ndarray,
    n_pairs: int,
    n_neighbor_nodes: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    n = adj.shape[0]
    binary = adj != 0
    adj_list = adjacency_list(binary)
    finite = np.isfinite(dist)
    diag_ok = bool(np.allclose(np.diag(dist), 0.0, atol=1e-6))
    symmetric = bool(np.allclose(dist, dist.T, atol=1e-6))
    integerish = bool(integer_like(dist[finite], atol=1e-5))
    neighbor_checked = 0
    neighbor_mismatch = 0
    neighbor_nodes = rng.choice(n, size=min(n_neighbor_nodes, n), replace=False)
    for node in neighbor_nodes:
        for nbr in adj_list[int(node)]:
            neighbor_checked += 1
            if abs(float(dist[int(node), int(nbr)]) - 1.0) > 1e-5:
                neighbor_mismatch += 1
    pair_checked = 0
    pair_mismatch = 0
    pair_disconnected_mismatch = 0
    if n >= 2 and n_pairs > 0:
        srcs = rng.integers(0, n, size=n_pairs)
        dsts = rng.integers(0, n, size=n_pairs)
        for src, dst in zip(srcs, dsts):
            pair_checked += 1
            bfs = bfs_distance(adj_list, int(src), int(dst))
            reported = dist[int(src), int(dst)]
            if bfs is None:
                if np.isfinite(reported) and float(reported) >= 0:
                    pair_disconnected_mismatch += 1
                    pair_mismatch += 1
            elif (not np.isfinite(reported)) or abs(float(reported) - float(bfs)) > 1e-5:
                pair_mismatch += 1
    return {
        "shape_ok": bool(dist.shape == adj.shape),
        "diag_zero": diag_ok,
        "symmetric": symmetric,
        "integer_like_hops": integerish,
        "finite_fraction": float(finite.mean()) if dist.size else None,
        "min": float(np.nanmin(dist)) if dist.size else None,
        "max": float(np.nanmax(dist)) if np.isfinite(dist).any() else None,
        "neighbor_pairs_checked": neighbor_checked,
        "neighbor_distance_mismatches": neighbor_mismatch,
        "sampled_pairs_checked": pair_checked,
        "sampled_pair_mismatches": pair_mismatch,
        "sampled_disconnected_but_finite": pair_disconnected_mismatch,
        "consistent_with_sampled_topology": bool(
            neighbor_mismatch == 0 and pair_mismatch == 0 and dist.shape == adj.shape and diag_ok
        ),
    }


def variant_paths(expected_relative: str) -> list[str]:
    path = Path(expected_relative)
    name = path.name
    variants = [expected_relative]
    if name.endswith(".pt"):
        variants.append((path.parent / name[:-3]).as_posix())  # missing ".pt"
        variants.append((path.parent / (name[:-3] + "pt")).as_posix())  # DISCOp23_LLpt
        variants.append((path.parent / (name[:-3] + ".PT")).as_posix())
    return list(dict.fromkeys(variants))


def resolve_expected_file(data_root: Path, expected_relative: str) -> ResolvedFile:
    tried = []
    for rel in variant_paths(expected_relative):
        tried.append(rel)
        path = data_root / rel
        if path.is_file():
            kind = "exact" if rel == expected_relative else "variant"
            return ResolvedFile(expected_relative, path, kind, tried)
    parent = data_root / Path(expected_relative).parent
    stem = Path(expected_relative).stem
    if parent.is_dir():
        matches = sorted(p for p in parent.iterdir() if p.is_file() and (p.name.startswith(stem) or p.stem.startswith(stem)))
        for match in matches:
            rel = relative_to(match, data_root)
            tried.append(rel)
            kind = "exact" if rel == expected_relative else "prefix"
            return ResolvedFile(expected_relative, match, kind, tried)
    return ResolvedFile(expected_relative, None, "missing", tried)


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tensor_content_hash(array: np.ndarray) -> str:
    arr = np.ascontiguousarray(array)
    return hashlib.sha256(arr.view(np.uint8)).hexdigest()


def classify_duplicate_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Classify exact-hash duplicate groups.

    records: iterable of dicts with keys hash_x, hash_xti, t, file, index
    """
    by_xti: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_x: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        by_xti[rec["hash_xti"]].append(rec)
        by_x[rec["hash_x"]].append(rec)

    complete_repeats = []
    identical_input_diff_target = []
    identical_x_multi = []
    for h, group in by_xti.items():
        if len(group) > 1:
            complete_repeats.append({"hash_xti": h, "count": len(group), "members": group})
    for h, group in by_x.items():
        if len(group) <= 1:
            continue
        identical_x_multi.append({"hash_x": h, "count": len(group), "members": group})
        targets = {int(item["t"]) for item in group}
        if len(targets) > 1:
            identical_input_diff_target.append({"hash_x": h, "targets": sorted(targets), "members": group})
    return {
        "n_records": len(records),
        "n_unique_x": len(by_x),
        "n_unique_complete": len(by_xti),
        "n_complete_repeat_groups": len(complete_repeats),
        "n_identical_x_groups": len(identical_x_multi),
        "n_identical_input_diff_target_groups": len(identical_input_diff_target),
        "complete_repeat_groups": complete_repeats[:50],
        "identical_input_diff_target_groups": identical_input_diff_target[:50],
    }


def channel_stats(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        return {"n": 0}
    finite_mask = np.isfinite(arr)
    finite = arr[finite_mask]
    qs = [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
    quantiles = {f"q{int(q * 100):02d}": float(np.quantile(finite, q)) for q in qs} if finite.size else {}
    std = float(finite.std()) if finite.size else None
    n_unique = None
    if finite.size and finite.size <= 2_000_000:
        n_unique = int(np.unique(finite).size)
    return {
        "n": n,
        "finite_fraction": float(finite_mask.mean()),
        "nan_count": int(np.isnan(arr).sum()),
        "inf_count": int(np.isinf(arr).sum()),
        "zero_fraction": float(np.mean(arr == 0.0)),
        "min": float(finite.min()) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
        "mean": float(finite.mean()) if finite.size else None,
        "std": std,
        "n_unique_finite": n_unique,
        "near_constant": bool(finite.size > 0 and (std is not None and std <= 1e-12)),
        "in_unit_interval": bool(finite.size == 0 or (float(finite.min()) >= -1e-12 and float(finite.max()) <= 1.0 + 1e-12)),
        **quantiles,
    }


def node_type_consistency(node_types: np.ndarray) -> dict[str, Any]:
    """node_types: [n_scenarios, n_nodes]."""
    arr = np.asarray(node_types)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return {"consistent": True, "n_inconsistent_nodes": 0, "codes": []}
    ref = arr[0]
    inconsistent = np.any(arr != ref, axis=0)
    codes = sorted({int(v) for v in np.unique(arr) if np.isfinite(v)})
    return {
        "consistent": bool(not np.any(inconsistent)),
        "n_inconsistent_nodes": int(np.count_nonzero(inconsistent)),
        "inconsistent_node_indices": np.flatnonzero(inconsistent)[:50].tolist(),
        "codes": codes,
        "unexpected_codes": [c for c in codes if c not in NODE_TYPE_MAP],
    }


def recovery_status(has_raw: bool, has_scaler: bool, scaler_maps_to_channels: bool) -> dict[str, Any]:
    exact_inverse = bool(has_scaler and scaler_maps_to_channels)
    return {
        "raw_values_available": has_raw,
        "fitted_scaler_available": has_scaler,
        "scaler_maps_to_released_channels": scaler_maps_to_channels,
        "exact_inverse_transform_available": exact_inverse,
        "can_recover_original_magnitudes": bool(has_raw or exact_inverse),
        "can_recover_original_angles": bool(has_raw or exact_inverse),
        "can_recover_per_phase_phasors": False,
        "new_fitted_scaler_restores_originals": False,
    }


def claim_assessment(name: str, conditions: Sequence[str], satisfied: Mapping[str, bool], release_satisfies: bool, note: str) -> dict[str, Any]:
    return {
        "claim": name,
        "conditions_needed": list(conditions),
        "condition_status": dict(satisfied),
        "release_satisfies": bool(release_satisfies),
        "note": note,
    }


def capability_row(
    family: str,
    outcome: str,
    required: Sequence[str],
    variables_exist: Mapping[str, bool],
    applicability: str,
    valid_interpretation: str,
    prohibited: str,
    evidence: str,
    unresolved: str,
    needs_new_source: bool,
) -> dict[str, Any]:
    return {
        "family": family,
        "outcome": outcome,
        "required_variables_assumptions": list(required),
        "variables_exist": dict(variables_exist),
        "applicability": applicability,
        "valid_interpretation": valid_interpretation,
        "prohibited_overinterpretation": prohibited,
        "evidence": evidence,
        "unresolved": unresolved,
        "needs_new_source_or_simulation": needs_new_source,
    }


def json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Not serializable: {type(obj)}")


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=json_default) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    names = list(fieldnames) if fieldnames else list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in names})


def evidence_item(
    item_id: str,
    claim: str,
    evidence_class: str,
    source: str,
    locator: str,
    finding: str,
    limitation: str,
) -> dict[str, str]:
    if evidence_class not in {"OBSERVED_IN_RELEASE", "DOCUMENTED_BY_AUTHOR", "DERIVED_MATHEMATICALLY", "UNVERIFIED"}:
        raise ValueError(evidence_class)
    return {
        "id": item_id,
        "claim": claim,
        "evidence_class": evidence_class,
        "source": source,
        "locator": locator,
        "finding": finding,
        "limitation": limitation,
    }


__all__ = [
    "DOCUMENTED_FEATURE_NAMES",
    "NODE_TYPE_MAP",
    "ELECTRICAL_CHANNELS",
    "NODE_TYPE_CHANNEL",
    "ResolvedFile",
    "as_path",
    "discover_data_root",
    "should_ignore",
    "iter_files",
    "relative_to",
    "file_digest",
    "file_crc32",
    "integer_like",
    "to_int64",
    "undirected_edge_count",
    "analyze_graph",
    "adjacency_list",
    "bfs_distance",
    "sampled_distance_checks",
    "variant_paths",
    "resolve_expected_file",
    "hash_bytes",
    "tensor_content_hash",
    "classify_duplicate_records",
    "channel_stats",
    "node_type_consistency",
    "recovery_status",
    "claim_assessment",
    "capability_row",
    "json_default",
    "dump_json",
    "write_csv",
    "evidence_item",
]
