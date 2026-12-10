"""Unit tests for loader, indexing, and integrity helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

import inspection as lib

ROOT = Path(__file__).resolve().parents[2]
_CLI = ROOT / "scripts" / "inspect_release.py"
_spec = importlib.util.spec_from_file_location("inspect_release", _CLI)
assert _spec is not None and _spec.loader is not None
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def test_discover_data_root(tmp_path: Path) -> None:
    nested = tmp_path / "Datasets" / "Datasets"
    (nested / "Adjacency_Matrices").mkdir(parents=True)
    (nested / "Feature_Matrices").mkdir()
    found = lib.discover_data_root(tmp_path, ["Datasets/Datasets", "Datasets"])
    assert found == nested.resolve()
    assert lib.discover_data_root(tmp_path, ["missing"]) is None


def test_resolve_discopt_alias(tmp_path: Path) -> None:
    target = tmp_path / "Feature_Matrices" / "LL"
    target.mkdir(parents=True)
    (target / "DISCOp23_LLpt").write_bytes(b"x")
    resolved = lib.resolve_expected_file(tmp_path, "Feature_Matrices/LL/DISCOp23_LL.pt")
    assert resolved.actual_path == target / "DISCOp23_LLpt"
    assert resolved.match_kind in {"variant", "prefix"}
    missing = lib.resolve_expected_file(tmp_path, "Feature_Matrices/LL/no_such.pt")
    assert missing.actual_path is None
    assert missing.match_kind == "missing"


def test_integer_like_and_target_range() -> None:
    assert lib.integer_like(np.array([0.0, 1.0, 38.0], dtype=np.float64))
    assert not lib.integer_like(np.array([0.2, 1.0]))
    t = lib.to_int64(np.array([0.0, 38.0], dtype=np.float64))
    n_nodes = 39
    assert np.all((t >= 0) & (t < n_nodes))


def test_parse_tensor_dataset_indexing() -> None:
    x = torch.zeros(4, 5, 9)
    t = torch.tensor([0.0, 1.0, 2.0, 4.0], dtype=torch.float64)
    i = torch.full((4,), 2, dtype=torch.int64)
    ds = TensorDataset(x, t, i)
    parsed = runner.parse_feature_object(ds)
    assert parsed["container"] == "TensorDataset"
    assert parsed["n_scenarios"] == 4
    x0, t0, i0 = ds[0]
    assert tuple(x0.shape) == (5, 9)
    assert int(t0.item()) == 0
    assert int(i0.item()) == 2


def test_graph_tree_not_inferred_from_edge_count_alone() -> None:
    disconnected = np.zeros((4, 4), dtype=np.float32)
    for u, v in [(0, 1), (1, 2), (2, 0)]:
        disconnected[u, v] = disconnected[v, u] = 1
    stats = lib.analyze_graph(disconnected)
    assert stats["n_undirected_edges"] == 3
    assert stats["e_equals_n_minus_1"] is True
    assert stats["is_connected"] is False
    assert stats["n_connected_components"] == 2
    assert stats["is_tree"] is False

    path = np.zeros((4, 4), dtype=np.float32)
    for u, v in [(0, 1), (1, 2), (2, 3)]:
        path[u, v] = path[v, u] = 1
    tree = lib.analyze_graph(path)
    assert tree["is_connected"]
    assert tree["e_equals_n_minus_1"]
    assert tree["is_tree"]
    assert tree["bidirectional_storage"]
    assert tree["n_self_loops"] == 0


def test_sampled_distance_matches_hops() -> None:
    adj = np.zeros((4, 4), dtype=np.float32)
    dist = np.zeros((4, 4), dtype=np.float32)
    for u, v in [(0, 1), (1, 2), (2, 3)]:
        adj[u, v] = adj[v, u] = 1
    for i in range(4):
        for j in range(4):
            dist[i, j] = abs(i - j)
    rng = np.random.default_rng(0)
    out = lib.sampled_distance_checks(adj, dist, n_pairs=20, n_neighbor_nodes=4, rng=rng)
    assert out["consistent_with_sampled_topology"]
    dist_bad = dist.copy()
    dist_bad[0, 1] = 2
    dist_bad[1, 0] = 2
    bad = lib.sampled_distance_checks(adj, dist_bad, n_pairs=8, n_neighbor_nodes=4, rng=np.random.default_rng(1))
    assert bad["neighbor_distance_mismatches"] >= 1
    assert not bad["consistent_with_sampled_topology"]


def test_duplicate_classification_requires_exact_hash() -> None:
    a = np.zeros((2, 2), dtype=np.float32)
    b = a.copy()
    c = a.copy()
    c[0, 0] = 1.0
    recs = [
        {"hash_x": lib.tensor_content_hash(a), "hash_xti": "h1", "t": 0, "file": "f", "index": 0},
        {"hash_x": lib.tensor_content_hash(b), "hash_xti": "h2", "t": 1, "file": "f", "index": 1},
        {"hash_x": lib.tensor_content_hash(c), "hash_xti": "h3", "t": 1, "file": "f", "index": 2},
    ]
    recs[0]["hash_xti"] = lib.hash_bytes(f"{recs[0]['hash_x']}|0|0".encode())
    recs[1]["hash_xti"] = lib.hash_bytes(f"{recs[1]['hash_x']}|1|0".encode())
    recs[2]["hash_xti"] = lib.hash_bytes(f"{recs[2]['hash_x']}|1|0".encode())
    out = lib.classify_duplicate_records(recs)
    assert out["n_identical_input_diff_target_groups"] == 1
    assert out["n_complete_repeat_groups"] == 0
    similar = a.copy()
    similar[0, 0] = 1e-6
    assert lib.tensor_content_hash(similar) != lib.tensor_content_hash(a)


def test_recovery_requires_original_scaler() -> None:
    none = lib.recovery_status(False, False, False)
    assert none["can_recover_original_magnitudes"] is False
    assert none["new_fitted_scaler_restores_originals"] is False
    raw = lib.recovery_status(True, False, False)
    assert raw["can_recover_original_magnitudes"] is True
    scaler = lib.recovery_status(False, True, True)
    assert scaler["exact_inverse_transform_available"] is True
    guessed = lib.recovery_status(False, True, False)
    assert guessed["can_recover_original_magnitudes"] is False


def test_node_type_consistency() -> None:
    ok = np.array([[0.0, 2.0, 5.0], [0.0, 2.0, 5.0]])
    bad = np.array([[0.0, 2.0], [0.0, 4.0]])
    assert lib.node_type_consistency(ok)["consistent"]
    cons = lib.node_type_consistency(bad)
    assert not cons["consistent"]
    assert cons["n_inconsistent_nodes"] == 1
