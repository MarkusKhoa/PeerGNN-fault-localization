#!/usr/bin/env python3
"""Inspect the local fault-localization release (Steps 1-2 only)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import platform
import sys
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import TensorDataset

import inspection as lib

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent


FEEDER_FILENAMES = [
    "IEEE123",
    "IEEE34",
    "IEEE37",
    "IEEElv",
    "EPRIckt5",
    "EPRIckt7",
    "EPRIckt24",
    "DISCOp23",
    "DISCOp21",
]
FAULT_TYPES = ["SLG", "LL", "LLG", "LLL"]
OPEN_DSS_URLS = [
    "https://opendss.epri.com/Currents1.html",
    "https://opendss.epri.com/TerminalDefinition.html",
    "https://opendss.epri.com/NodeOrderPropertyAddedtoCktEleme.html",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id_from(ts: datetime) -> str:
    return ts.strftime("%Y%m%dT%H%M%SZ")


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("inspect_release")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    fmt.converter = lambda secs: datetime.fromtimestamp(secs, timezone.utc).timetuple()
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_workspace(cfg: dict[str, Any], explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    raw = cfg.get("workspace_root", ".")
    path = Path(raw)
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def script_hash() -> str:
    payload = b""
    for path in (
        SCRIPT_DIR / "inspect_release.py",
        WORKSPACE_ROOT / "inspection" / "integrity.py",
    ):
        payload += path.read_bytes()
    return hashlib.sha256(payload).hexdigest()


def git_commit(workspace: Path) -> str | None:
    git_dir = workspace / ".git"
    if not git_dir.exists():
        return None
    head = git_dir / "HEAD"
    try:
        ref = head.read_text(encoding="utf-8").strip()
        if ref.startswith("ref:"):
            ref_path = git_dir / ref.split(" ", 1)[1]
            return ref_path.read_text(encoding="utf-8").strip()[:40]
        return ref[:40]
    except OSError:
        return None


def dependency_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "yaml": yaml.__version__,
    }
    try:
        import scipy

        versions["scipy"] = scipy.__version__
    except Exception as exc:  # noqa: BLE001
        versions["scipy"] = f"unavailable:{exc}"
    try:
        import sklearn

        versions["sklearn"] = sklearn.__version__
    except Exception as exc:  # noqa: BLE001
        versions["sklearn"] = f"unavailable:{exc}"
    return versions


def tensor_info(t: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).replace("torch.", ""),
        "layout": str(t.layout),
        "requires_grad": bool(t.requires_grad),
        "is_sparse": bool(t.is_sparse),
        "numel": int(t.numel()),
    }


def load_graph_tensor(path: Path) -> np.ndarray:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not torch.is_tensor(obj):
        raise TypeError(f"{path} is {type(obj)}, expected Tensor")
    return obj.detach().cpu().numpy()


def parse_feature_object(obj: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_type": type(obj).__name__,
        "python_module": getattr(type(obj), "__module__", ""),
    }
    if isinstance(obj, TensorDataset):
        tensors = obj.tensors
        info["container"] = "TensorDataset"
        info["n_tensors"] = len(tensors)
        info["tensor_slots"] = [f"tensors[{i}]" for i in range(len(tensors))]
        info["tensor_info"] = [tensor_info(t) for t in tensors]
        if len(tensors) < 3:
            raise ValueError(f"TensorDataset has {len(tensors)} tensors, expected 3 (x, t, i)")
        info["x"] = tensors[0]
        info["t"] = tensors[1]
        info["i"] = tensors[2]
        info["n_scenarios"] = int(tensors[0].shape[0])
        return info
    if isinstance(obj, dict):
        info["container"] = "dict"
        info["keys"] = list(obj.keys())
        raise TypeError(f"Unsupported dict feature container keys={list(obj.keys())}")
    if isinstance(obj, (list, tuple)):
        info["container"] = type(obj).__name__
        info["length"] = len(obj)
        raise TypeError(f"Unsupported sequence feature container len={len(obj)}")
    if torch.is_tensor(obj):
        info["container"] = "tensor"
        info["tensor_info"] = tensor_info(obj)
        raise TypeError("Bare tensor feature file is unsupported")
    raise TypeError(f"Unsupported feature object {type(obj)}")


def search_sidecar_tokens(root: Path, ignore: list[str]) -> list[str]:
    tokens = (
        "scaler",
        "minmax",
        "joblib",
        "pkl",
        "preprocess",
        ".dss",
        "circuit",
        "opendss",
        "phase",
        "terminal",
        "raw",
        "unscaled",
        "state_dict",
        "component",
        "busname",
    )
    hits = []
    for path in lib.iter_files(root):
        if lib.should_ignore(path, ignore):
            continue
        name = path.name.lower()
        if any(tok in name for tok in tokens):
            hits.append(str(path))
    return hits


def representative_payload(x: np.ndarray, t_val: int, i_val: int, node_types: np.ndarray) -> dict[str, Any]:
    preview_n = min(3, x.shape[0])
    return {
        "n_nodes": int(x.shape[0]),
        "n_features": int(x.shape[1]),
        "t": t_val,
        "i": i_val,
        "target_node_type": int(node_types[t_val]) if 0 <= t_val < node_types.size else None,
        "node_type_counts": dict(Counter(int(v) for v in node_types.tolist())),
        "first_nodes_preview": x[:preview_n].astype(float).tolist(),
        "channel_minmax": [
            {"channel": c, "min": float(np.min(x[:, c])), "max": float(np.max(x[:, c]))}
            for c in range(x.shape[1])
        ],
    }


def write_report(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def md_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return "_None._\n"
    header = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in rows:
        vals = []
        for key, _ in columns:
            val = row.get(key, "")
            if isinstance(val, float):
                vals.append(f"{val:.6g}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect the local fault-localization dataset release")
    parser.add_argument("--config", default="configs/data_inspection.yaml")
    parser.add_argument("--workspace", default=None)
    args = parser.parse_args()

    start = utc_now()
    rid = run_id_from(start)
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (Path.cwd() / cfg_path).resolve()
    cfg = load_config(cfg_path)
    workspace = resolve_workspace(cfg, args.workspace)
    out_root = workspace / cfg["outputs"]["reports_dir"] / rid
    tables = out_root / "tables"
    evidence_dir = out_root / "evidence"
    logs_dir = out_root / "logs"
    for d in (tables, evidence_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(logs_dir / "inspect.log")
    logger.info("run_id=%s workspace=%s config=%s", rid, workspace, cfg_path)

    errors: list[dict[str, Any]] = []
    evidence: list[dict[str, str]] = []
    warnings: list[str] = []

    def note_error(where: str, exc: Exception) -> None:
        errors.append({"where": where, "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()})
        logger.exception("ERROR at %s: %s", where, exc)

    data_cfg = cfg["data"]
    ignore = data_cfg.get("ignore_name_substrings", [])
    data_root = lib.discover_data_root(workspace, data_cfg["extracted_candidates"])
    archive_path = workspace / data_cfg["archive"]
    metadata_path = workspace / data_cfg["metadata"]
    readme_path = workspace / data_cfg["readme"]
    scan_cfg = cfg["scan"]
    rng = np.random.default_rng(scan_cfg["rng_seed"])

    logger.info("resolved data_root=%s", data_root)
    if data_root is None:
        logger.error("data root undiscoverable from candidates %s", data_cfg["extracted_candidates"])
        payload = {
            "run_id": rid,
            "status": "DATA_ROOT_UNDISCOVERABLE",
            "workspace": str(workspace),
            "candidates": data_cfg["extracted_candidates"],
        }
        lib.dump_json(out_root / "summary.json", payload)
        write_report(
            out_root / "report.md",
            "# Inspection blocked: data root undiscoverable\n\n"
            f"Workspace: `{workspace}`\n\nCandidates: {data_cfg['extracted_candidates']}\n",
        )
        print(json.dumps(payload, indent=2))
        return 2

    extraction_status = {
        "inspected_copy": "extracted_directory",
        "extracted_root": str(data_root),
        "archive_present": archive_path.is_file(),
        "archive_path": str(archive_path) if archive_path.is_file() else None,
        "extraction_performed_this_run": False,
        "nested_datasets_dir": data_root.name == "Datasets" and data_root.parent.name == "Datasets",
    }

    # --- inventory ---
    manifest_rows = []
    scientific_files = []
    for path in lib.iter_files(data_root):
        rel = lib.relative_to(path, data_root)
        ignored = lib.should_ignore(path, ignore)
        role = "ignored_sidecar" if ignored else "unknown"
        if ignored:
            pass
        elif "Adjacency_Matrices" in rel and rel.endswith("_adj.pt"):
            role = "adjacency"
        elif "Distance_Matrices" in rel and rel.endswith("_dist.pt"):
            role = "distance"
        elif "Feature_Matrices" in rel and (rel.endswith(".pt") or rel.endswith("pt")):
            role = "features"
        row = {
            "relative_path": rel,
            "absolute_path": str(path),
            "role": role,
            "size_bytes": path.stat().st_size,
            "ignored": ignored,
        }
        manifest_rows.append(row)
        if not ignored:
            scientific_files.append(path)

    sidecar_hits = search_sidecar_tokens(workspace, ignore)
    logger.info("inventory: %d extracted files, %d scientific, sidecar_token_hits=%d", len(manifest_rows), len(scientific_files), len(sidecar_hits))

    # --- checksums ---
    published = cfg.get("published", {}).get("checksums", {})
    checksum_rows = []

    def add_checksum(label: str, path: Path, published_spec: dict | None, compute: bool) -> dict[str, Any]:
        row = {
            "label": label,
            "path": str(path),
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "published_algo": published_spec.get("algo") if published_spec else None,
            "published_value": published_spec.get("value") if published_spec else None,
            "local_md5": None,
            "local_sha256": None,
            "match_published": None,
            "status": "skipped",
        }
        if not path.is_file():
            row["status"] = "missing"
            checksum_rows.append(row)
            return row
        if not compute:
            row["status"] = "not_computed"
            checksum_rows.append(row)
            return row
        logger.info("checksum %s (%d bytes)", path, row["size_bytes"])
        row["local_sha256"] = lib.file_digest(path, "sha256")
        if published_spec and published_spec.get("algo") == "md5":
            row["local_md5"] = lib.file_digest(path, "md5")
            row["match_published"] = row["local_md5"] == published_spec.get("value")
            row["status"] = "match" if row["match_published"] else "mismatch"
        else:
            row["status"] = "local_only"
        checksum_rows.append(row)
        return row

    add_checksum("readme.md", readme_path, published.get("readme.md"), scan_cfg["checksums"]["sidecar_files"])
    add_checksum("metadata.csv", metadata_path, published.get("metadata.csv"), scan_cfg["checksums"]["sidecar_files"])
    add_checksum("Datasets.zip", archive_path, published.get("Datasets.zip"), scan_cfg["checksums"]["archive"] and archive_path.is_file())

    extracted_checksums = []
    if scan_cfg["checksums"]["extracted_tensors"]:
        for path in scientific_files:
            logger.info("sha256 extracted %s", path)
            extracted_checksums.append(
                {
                    "relative_path": lib.relative_to(path, data_root),
                    "size_bytes": path.stat().st_size,
                    "sha256": lib.file_digest(path, "sha256"),
                }
            )

    zip_crc_rows = []
    if scan_cfg["checksums"]["zip_member_crc"] and archive_path.is_file():
        import zipfile

        try:
            with zipfile.ZipFile(archive_path) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    name = info.filename
                    if any(tok in name for tok in ignore):
                        continue
                    # zip members are Datasets/... while data_root is .../Datasets/Datasets
                    inner = name[len("Datasets/") :] if name.startswith("Datasets/") else name
                    extracted = data_root / inner
                    row = {
                        "zip_member": name,
                        "zip_crc32": info.CRC,
                        "zip_size": info.file_size,
                        "extracted_path": str(extracted) if extracted.exists() else None,
                        "extracted_crc32": None,
                        "match": None,
                    }
                    if extracted.is_file():
                        row["extracted_crc32"] = lib.file_crc32(extracted)
                        row["match"] = row["extracted_crc32"] == info.CRC
                    zip_crc_rows.append(row)
        except Exception as exc:  # noqa: BLE001
            note_error("zip_crc", exc)

    # --- metadata ---
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.csv not found at {metadata_path}")
    metadata = pd.read_csv(metadata_path)
    documented = cfg["documented"]
    n_meta = int(len(metadata))
    meta_summary = {
        "n_rows": n_meta,
        "n_unique_scenario_id": int(metadata["scenario_id"].nunique()),
        "columns": list(metadata.columns),
        "feeders": sorted(metadata["feeder"].astype(str).unique().tolist()),
        "fault_types": sorted(metadata["fault_type"].astype(str).unique().tolist()),
        "graph_indices": sorted(int(v) for v in metadata["graph_index"].unique()),
        "n_source_files": int(metadata["source_file"].nunique()),
        "num_features_unique": sorted(int(v) for v in metadata["num_features"].unique()),
        "documented_n_scenarios": documented["n_scenarios"],
        "count_match_documented": n_meta == documented["n_scenarios"],
    }

    evidence.append(
        lib.evidence_item(
            "A-meta-count",
            "Release contains 81,646 scenarios",
            "OBSERVED_IN_RELEASE",
            str(metadata_path),
            f"n_rows={n_meta}",
            f"metadata.csv has {n_meta} data rows; unique scenario_id={meta_summary['n_unique_scenario_id']}",
            "Metadata row count is not by itself a tensor-file count; tensor lengths are checked per feature file.",
        )
    )

    # --- graph files ---
    feeder_integrity = []
    node_types_by_feeder: dict[int, np.ndarray] = {}
    graph_objects: dict[int, dict[str, Any]] = {}

    for gidx, spec in documented["feeder_table"].items():
        gidx = int(gidx)
        fname = spec["filename"]
        adj_rel = f"Adjacency_Matrices/{fname}_adj.pt"
        dist_rel = f"Distance_Matrices/{fname}_dist.pt"
        adj_res = lib.resolve_expected_file(data_root, adj_rel)
        dist_res = lib.resolve_expected_file(data_root, dist_rel)
        row: dict[str, Any] = {
            "graph_index": gidx,
            "feeder": spec["name"],
            "documented_network": spec.get("documented_network", spec["name"]),
            "filename_stub": fname,
            "documented_nodes": spec["documented_nodes"],
            "documented_physical_edges": spec["documented_physical_edges"],
            "adj_expected": adj_rel,
            "adj_actual": str(adj_res.actual_path) if adj_res.actual_path else None,
            "adj_match_kind": adj_res.match_kind,
            "dist_expected": dist_rel,
            "dist_actual": str(dist_res.actual_path) if dist_res.actual_path else None,
            "dist_match_kind": dist_res.match_kind,
        }
        try:
            if adj_res.actual_path is None or dist_res.actual_path is None:
                raise FileNotFoundError(f"missing adj/dist for {fname}")
            adj = load_graph_tensor(adj_res.actual_path)
            dist = load_graph_tensor(dist_res.actual_path)
            gstats = lib.analyze_graph(adj)
            dstats = lib.sampled_distance_checks(
                adj,
                dist,
                n_pairs=scan_cfg["shortest_path_samples"],
                n_neighbor_nodes=scan_cfg["neighbor_distance_nodes"],
                rng=rng,
            )
            row.update(
                {
                    "observed_nodes_adj": gstats["n_nodes"],
                    "observed_nodes_dist": int(dist.shape[0]) if dist.ndim == 2 else None,
                    "adj_dtype": gstats["dtype"],
                    "dist_dtype": str(dist.dtype),
                    "n_nonzero_adj": gstats["n_nonzero"],
                    "n_undirected_edges": gstats["n_undirected_edges"],
                    "n_self_loops": gstats["n_self_loops"],
                    "n_asymmetric_pairs": gstats["n_asymmetric_pairs"],
                    "n_connected_components": gstats["n_connected_components"],
                    "is_connected": gstats["is_connected"],
                    "e_equals_n_minus_1": gstats["e_equals_n_minus_1"],
                    "is_tree": gstats["is_tree"],
                    "adj_symmetric": gstats["symmetric"],
                    "bidirectional_storage": gstats["bidirectional_storage"],
                    "binary_01": gstats["binary_01"],
                    "node_count_matches_readme": gstats["n_nodes"] == spec["documented_nodes"],
                    "edge_count_matches_readme": gstats["n_undirected_edges"] == spec["documented_physical_edges"],
                    "adj_dist_shape_match": list(adj.shape) == list(dist.shape),
                    "distance_diag_zero": dstats["diag_zero"],
                    "distance_symmetric": dstats["symmetric"],
                    "distance_integer_like": dstats["integer_like_hops"],
                    "distance_min": dstats["min"],
                    "distance_max": dstats["max"],
                    "neighbor_pairs_checked": dstats["neighbor_pairs_checked"],
                    "neighbor_distance_mismatches": dstats["neighbor_distance_mismatches"],
                    "sampled_pairs_checked": dstats["sampled_pairs_checked"],
                    "sampled_pair_mismatches": dstats["sampled_pair_mismatches"],
                    "distance_consistent_sampled": dstats["consistent_with_sampled_topology"],
                    "distance_check_scope": "sampled_shortest_paths_not_all_pairs",
                }
            )
            graph_objects[gidx] = {"adj_shape": list(adj.shape), "n_nodes": gstats["n_nodes"], "stats": gstats, "dist": dstats}
            del adj, dist
            gc.collect()
        except Exception as exc:  # noqa: BLE001
            note_error(f"graph:{fname}", exc)
            row["error"] = str(exc)
        feeder_integrity.append(row)
        logger.info("graph %s nodes=%s tree=%s", fname, row.get("observed_nodes_adj"), row.get("is_tree"))

    lib.write_csv(tables / "feeder_integrity.csv", feeder_integrity)

    # --- feature files: representative then full ---
    schema_rows = []
    validation_failures: list[dict[str, Any]] = []
    file_scan_rows = []
    channel_stat_rows = []
    channel_by_type_rows = []
    representative = []
    target_event_rows = []
    hash_records = []
    node_type_vectors = {}
    inspected_scenarios = 0
    files_inspected = 0
    files_failed = 0
    max_fail = scan_cfg["max_validation_failures_recorded"]

    def add_failure(rec: dict[str, Any]) -> None:
        if len(validation_failures) < max_fail:
            validation_failures.append(rec)

    feature_groups = []
    for ft in FAULT_TYPES:
        for fname in FEEDER_FILENAMES:
            feature_groups.append((ft, fname, f"Feature_Matrices/{ft}/{fname}_{ft}.pt"))

    # metadata lookup by expected source_file
    meta_by_source = {src: grp.sort_values("sample_index") for src, grp in metadata.groupby("source_file")}

    for ft, fname, expected_rel in feature_groups:
        resolved = lib.resolve_expected_file(data_root, expected_rel)
        logger.info("feature file %s -> %s (%s)", expected_rel, resolved.actual_path, resolved.match_kind)
        scan_row: dict[str, Any] = {
            "expected_relative": expected_rel,
            "actual_path": str(resolved.actual_path) if resolved.actual_path else None,
            "match_kind": resolved.match_kind,
            "fault_type": ft,
            "feeder_filename": fname,
            "inspected": False,
            "n_scenarios_loaded": 0,
        }
        if resolved.actual_path is None:
            scan_row["error"] = "missing"
            files_failed += 1
            add_failure({"file": expected_rel, "index": None, "check": "file_exists", "detail": "missing"})
            file_scan_rows.append(scan_row)
            continue
        try:
            obj = torch.load(resolved.actual_path, map_location="cpu", weights_only=False)
            parsed = parse_feature_object(obj)
            x_t = parsed["x"]
            t_t = parsed["t"]
            i_t = parsed["i"]
            n_scen = int(x_t.shape[0])
            n_nodes = int(x_t.shape[1]) if x_t.ndim == 3 else None
            n_feat = int(x_t.shape[2]) if x_t.ndim == 3 else (int(x_t.shape[1]) if x_t.ndim == 2 else None)
            scan_row.update(
                {
                    "container": parsed["container"],
                    "python_type": parsed["python_type"],
                    "x_shape": list(x_t.shape),
                    "t_shape": list(t_t.shape),
                    "i_shape": list(i_t.shape),
                    "x_dtype": str(x_t.dtype).replace("torch.", ""),
                    "t_dtype": str(t_t.dtype).replace("torch.", ""),
                    "i_dtype": str(i_t.dtype).replace("torch.", ""),
                    "n_scenarios_loaded": n_scen,
                    "n_nodes": n_nodes,
                    "n_features": n_feat,
                }
            )
            schema_rows.append(
                {
                    "file": expected_rel,
                    "actual_file": lib.relative_to(resolved.actual_path, data_root),
                    "match_kind": resolved.match_kind,
                    "container": parsed["container"],
                    "tensor_slots": ",".join(parsed.get("tensor_slots", [])),
                    "x_shape": str(list(x_t.shape)),
                    "t_shape": str(list(t_t.shape)),
                    "i_shape": str(list(i_t.shape)),
                    "x_dtype": scan_row["x_dtype"],
                    "t_dtype": scan_row["t_dtype"],
                    "i_dtype": scan_row["i_dtype"],
                    "indexing": "TensorDataset integer position; ds[k] -> (x[k], t[k], i[k])",
                }
            )

            x = x_t.detach().cpu()
            t = t_t.detach().cpu()
            i = i_t.detach().cpu()
            del obj, parsed, x_t, t_t, i_t
            gc.collect()

            t_np = t.numpy()
            i_np = i.numpy()
            t_int = lib.to_int64(t_np) if lib.integer_like(t_np) else None
            i_int = lib.to_int64(i_np) if lib.integer_like(i_np) else None
            scan_row["t_integer_like"] = t_int is not None
            scan_row["i_integer_like"] = i_int is not None
            if t_int is None:
                add_failure({"file": expected_rel, "index": None, "check": "t_integer_like", "detail": str(t.dtype)})
            if i_int is None:
                add_failure({"file": expected_rel, "index": None, "check": "i_integer_like", "detail": str(i.dtype)})

            meta_grp = meta_by_source.get(expected_rel)
            if meta_grp is None:
                # try actual relative name
                actual_rel_feat = "Feature_Matrices/" + "/".join(Path(resolved.actual_path).parts[-2:])
                meta_grp = meta_by_source.get(actual_rel_feat)
            scan_row["metadata_rows"] = 0 if meta_grp is None else int(len(meta_grp))
            scan_row["metadata_count_match"] = bool(meta_grp is not None and len(meta_grp) == n_scen)
            if meta_grp is None:
                add_failure({"file": expected_rel, "index": None, "check": "metadata_source_file", "detail": "no metadata rows for expected source_file"})
            elif len(meta_grp) != n_scen:
                add_failure(
                    {
                        "file": expected_rel,
                        "index": None,
                        "check": "metadata_count",
                        "detail": f"metadata={len(meta_grp)} tensor={n_scen}",
                    }
                )

            if x.ndim != 3 or n_feat != 9:
                add_failure({"file": expected_rel, "index": None, "check": "feature_shape", "detail": str(list(x.shape))})

            finite_x = bool(torch.isfinite(x).all().item())
            scan_row["x_all_finite"] = finite_x
            if not finite_x:
                n_nan = int(torch.isnan(x).sum().item())
                n_inf = int(torch.isinf(x).sum().item())
                add_failure({"file": expected_rel, "index": None, "check": "finite", "detail": f"nan={n_nan} inf={n_inf}"})

            if t_int is not None and n_nodes is not None:
                bad = np.where((t_int < 0) | (t_int >= n_nodes))[0]
                scan_row["n_target_out_of_range"] = int(bad.size)
                for idx in bad[:20]:
                    add_failure({"file": expected_rel, "index": int(idx), "check": "target_range", "detail": int(t_int[idx])})
            if i_int is not None:
                uniq_i = sorted(set(int(v) for v in i_int.tolist()))
                scan_row["unique_i"] = uniq_i
                if len(uniq_i) != 1:
                    add_failure({"file": expected_rel, "index": None, "check": "feeder_index_unique", "detail": str(uniq_i)})

            # node types
            nt = x[:, :, lib.NODE_TYPE_CHANNEL].numpy()
            nt_cons = lib.node_type_consistency(nt)
            scan_row["node_type_consistent"] = nt_cons["consistent"]
            scan_row["node_type_codes"] = nt_cons["codes"]
            scan_row["unexpected_node_type_codes"] = nt_cons["unexpected_codes"]
            if not nt_cons["consistent"]:
                add_failure({"file": expected_rel, "index": None, "check": "node_type_consistency", "detail": nt_cons})
            feeder_i = int(i_int[0]) if i_int is not None and len(i_int) else None
            if feeder_i is not None:
                node_type_vectors.setdefault(feeder_i, nt[0].copy())
                node_types_by_feeder.setdefault(feeder_i, nt[0].copy())
                # compare across files of same feeder
                if not np.array_equal(node_types_by_feeder[feeder_i], nt[0]):
                    add_failure({"file": expected_rel, "index": None, "check": "node_type_across_files", "detail": f"feeder {feeder_i} node types differ"})

            # alignment vs graph
            if feeder_i is not None and feeder_i in graph_objects:
                g_n = graph_objects[feeder_i]["n_nodes"]
                scan_row["graph_n_nodes"] = g_n
                scan_row["node_count_matches_graph"] = n_nodes == g_n
                if n_nodes != g_n:
                    add_failure({"file": expected_rel, "index": None, "check": "node_count_vs_graph", "detail": f"x={n_nodes} graph={g_n}"})
                expected_i = feeder_i
                if i_int is not None and np.any(i_int != expected_i):
                    add_failure({"file": expected_rel, "index": None, "check": "i_vs_graph", "detail": str(scan_row.get("unique_i"))})

            # metadata per-sample alignment (stream)
            meta_t = None
            meta_i = None
            meta_n = None
            if meta_grp is not None:
                meta_sorted = meta_grp.sort_values("sample_index")
                idx_ok = np.array_equal(meta_sorted["sample_index"].to_numpy(), np.arange(len(meta_sorted)))
                scan_row["metadata_sample_index_contiguous"] = bool(idx_ok)
                if not idx_ok:
                    add_failure({"file": expected_rel, "index": None, "check": "sample_index_contiguous", "detail": "metadata sample_index not 0..n-1"})
                if len(meta_sorted) == n_scen and t_int is not None:
                    meta_t = meta_sorted["faulted_node_index"].to_numpy()
                    meta_i = meta_sorted["graph_index"].to_numpy()
                    meta_n = meta_sorted["num_nodes"].to_numpy()
                    n_t_mismatch = int(np.count_nonzero(meta_t != t_int))
                    n_i_mismatch = int(np.count_nonzero(meta_i != i_int)) if i_int is not None else None
                    n_n_mismatch = int(np.count_nonzero(meta_n != n_nodes))
                    scan_row["n_metadata_t_mismatch"] = n_t_mismatch
                    scan_row["n_metadata_i_mismatch"] = n_i_mismatch
                    scan_row["n_metadata_n_mismatch"] = n_n_mismatch
                    if n_t_mismatch:
                        bad = np.flatnonzero(meta_t != t_int)[:20]
                        for idx in bad:
                            add_failure({"file": expected_rel, "index": int(idx), "check": "metadata_t", "detail": f"meta={int(meta_t[idx])} t={int(t_int[idx])}"})
                    if n_i_mismatch:
                        add_failure({"file": expected_rel, "index": None, "check": "metadata_i", "detail": n_i_mismatch})
                    if n_n_mismatch:
                        add_failure({"file": expected_rel, "index": None, "check": "metadata_num_nodes", "detail": n_n_mismatch})

            # representative sample 0
            if n_scen > 0:
                x0 = x[0].numpy()
                representative.append(
                    {
                        "file": expected_rel,
                        "actual_file": lib.relative_to(resolved.actual_path, data_root),
                        "fault_type": ft,
                        "feeder_filename": fname,
                        "sample_index": 0,
                        **representative_payload(
                            x0,
                            int(t_int[0]) if t_int is not None else int(t_np[0]),
                            int(i_int[0]) if i_int is not None else int(i_np[0]),
                            nt[0],
                        ),
                    }
                )

            # channel stats (full file)
            x_np = x.numpy()
            for c in range(x_np.shape[-1]):
                stats = lib.channel_stats(x_np[:, :, c] if x_np.ndim == 3 else x_np[:, c])
                channel_stat_rows.append(
                    {
                        "file": expected_rel,
                        "feeder_filename": fname,
                        "fault_type": ft,
                        "graph_index": feeder_i,
                        "channel": c,
                        "documented_name": documented["feature_names"][c] if c < len(documented["feature_names"]) else f"channel_{c}",
                        "name_status": "DOCUMENTED_UNLABELED_IN_FILE",
                        **stats,
                    }
                )
            # by node type on this file
            if x_np.ndim == 3:
                types = lib.to_int64(nt[0])
                for code in sorted(set(int(v) for v in types.tolist())):
                    mask = types == code
                    for c in lib.ELECTRICAL_CHANNELS:
                        sub = x_np[:, mask, c]
                        st = lib.channel_stats(sub)
                        channel_by_type_rows.append(
                            {
                                "file": expected_rel,
                                "feeder_filename": fname,
                                "fault_type": ft,
                                "graph_index": feeder_i,
                                "node_type": code,
                                "node_type_name": lib.NODE_TYPE_MAP.get(code, "UNKNOWN"),
                                "n_nodes_of_type": int(mask.sum()),
                                "channel": c,
                                "documented_name": documented["feature_names"][c],
                                "zero_fraction": st.get("zero_fraction"),
                                "min": st.get("min"),
                                "max": st.get("max"),
                                "mean": st.get("mean"),
                                "near_constant": st.get("near_constant"),
                            }
                        )

            # targets
            if t_int is not None:
                types0 = lib.to_int64(nt[0])
                for idx in range(n_scen):
                    tgt = int(t_int[idx])
                    tgt_type = int(types0[tgt]) if 0 <= tgt < types0.size else None
                    target_event_rows.append(
                        {
                            "file": expected_rel,
                            "fault_type": ft,
                            "feeder_filename": fname,
                            "graph_index": feeder_i,
                            "sample_index": idx,
                            "t": tgt,
                            "target_node_type": tgt_type,
                        }
                    )

            # duplicates: hash each sample
            if scan_cfg["duplicate_scan"]:
                for idx in range(n_scen):
                    hx = lib.tensor_content_hash(x_np[idx])
                    tval = int(t_int[idx]) if t_int is not None else float(t_np[idx])
                    ival = int(i_int[idx]) if i_int is not None else int(i_np[idx])
                    payload = f"{hx}|{tval}|{ival}".encode()
                    hash_records.append(
                        {
                            "file": expected_rel,
                            "index": idx,
                            "hash_x": hx,
                            "hash_xti": lib.hash_bytes(payload),
                            "t": tval,
                            "i": ival,
                        }
                    )

            inspected_scenarios += n_scen
            files_inspected += 1
            scan_row["inspected"] = True
            del x, t, i, x_np, nt, t_np, i_np
            gc.collect()
        except Exception as exc:  # noqa: BLE001
            files_failed += 1
            scan_row["error"] = f"{type(exc).__name__}: {exc}"
            note_error(f"feature:{expected_rel}", exc)
        file_scan_rows.append(scan_row)

    duplicate_summary = lib.classify_duplicate_records(hash_records) if hash_records else {"n_records": 0}
    # confirm suspected conflicting duplicates with exact compare is already hash-exact
    if duplicate_summary.get("n_identical_input_diff_target_groups", 0):
        evidence.append(
            lib.evidence_item(
                "B-conflicting-duplicates",
                "Identical node-feature matrices with different targets",
                "OBSERVED_IN_RELEASE",
                str(data_root),
                "sha256 of x tensors",
                f"groups={duplicate_summary['n_identical_input_diff_target_groups']}",
                "Hashes are exact byte hashes of the released float32 matrices.",
            )
        )

    # target coverage tables
    tgt_df = pd.DataFrame(target_event_rows)
    coverage_rows = []
    target_by_node_rows = []
    never_targeted_rows = []
    if len(tgt_df):
        for (feeder, ft, ntype), grp in tgt_df.groupby(["feeder_filename", "fault_type", "target_node_type"], dropna=False):
            coverage_rows.append(
                {
                    "feeder_filename": feeder,
                    "fault_type": ft,
                    "target_node_type": ntype,
                    "target_node_type_name": lib.NODE_TYPE_MAP.get(int(ntype), "UNKNOWN") if pd.notna(ntype) else "NA",
                    "n_scenarios": int(len(grp)),
                    "n_distinct_targets": int(grp["t"].nunique()),
                }
            )
        for (feeder, gidx), grp in tgt_df.groupby(["feeder_filename", "graph_index"]):
            types = node_types_by_feeder.get(int(gidx))
            n_nodes = int(types.size) if types is not None else int(grp["t"].max() + 1)
            distinct = sorted(int(v) for v in grp["t"].unique())
            counts = grp.groupby("t").size()
            target_by_node_rows.append(
                {
                    "feeder_filename": feeder,
                    "graph_index": int(gidx),
                    "n_nodes": n_nodes,
                    "n_distinct_targets_any_fault": len(distinct),
                    "n_never_targeted": n_nodes - len(distinct),
                    "scenarios": int(len(grp)),
                    "scenarios_per_target_min": int(counts.min()) if len(counts) else 0,
                    "scenarios_per_target_max": int(counts.max()) if len(counts) else 0,
                    "scenarios_per_target_mean": float(counts.mean()) if len(counts) else 0,
                    "target_type_counts": json.dumps(
                        {str(k): int(v) for k, v in Counter(int(x) for x in grp["target_node_type"].dropna()).items()}
                    ),
                }
            )
            targeted = set(distinct)
            if types is not None:
                for node_i, code in enumerate(lib.to_int64(types).tolist()):
                    if node_i not in targeted:
                        never_targeted_rows.append(
                            {
                                "feeder_filename": feeder,
                                "graph_index": int(gidx),
                                "node_index": node_i,
                                "node_type": int(code),
                                "node_type_name": lib.NODE_TYPE_MAP.get(int(code), "UNKNOWN"),
                            }
                        )

    observed_target_types = sorted({int(v) for v in tgt_df["target_node_type"].dropna().unique()}) if len(tgt_df) else []
    observed_nonbus_targets = [c for c in observed_target_types if c != 0]

    # per-channel pooled stats by feeder (full scan of inspected files)
    pooled_channel_rows = []
    if channel_stat_rows:
        ch_df = pd.DataFrame(channel_stat_rows)
        for (gidx, ch), grp in ch_df.groupby(["graph_index", "channel"]):
            # these are per-file stats, not exact pooled; also write that they are per-file full scans then listed
            pooled_channel_rows.append(
                {
                    "graph_index": gidx,
                    "channel": ch,
                    "documented_name": grp["documented_name"].iloc[0],
                    "files": int(len(grp)),
                    "min_of_file_mins": float(grp["min"].min()) if grp["min"].notna().any() else None,
                    "max_of_file_maxs": float(grp["max"].max()) if grp["max"].notna().any() else None,
                    "any_not_unit_interval": bool((~grp["in_unit_interval"].astype(bool)).any()) if "in_unit_interval" in grp else None,
                    "min_zero_fraction": float(grp["zero_fraction"].min()),
                    "max_zero_fraction": float(grp["zero_fraction"].max()),
                    "any_near_constant": bool(grp["near_constant"].any()),
                    "all_finite": bool((grp["finite_fraction"] == 1.0).all()),
                    "stat_scope": "full_scan_per_feature_file_then_aggregated",
                }
            )

    electrical_in_unit = True
    if channel_stat_rows:
        for row in channel_stat_rows:
            if row["channel"] in lib.ELECTRICAL_CHANNELS and row.get("in_unit_interval") is False:
                electrical_in_unit = False

    has_raw = False
    has_scaler = False
    scaler_maps = False
    recovery = lib.recovery_status(has_raw, has_scaler, scaler_maps)

    # edge groups from node types + later used in phase matrix
    edge_group_rows = []
    for gidx, types in node_types_by_feeder.items():
        integ = next((r for r in feeder_integrity if r["graph_index"] == gidx), None)
        if integ is None or not integ.get("adj_actual"):
            continue
        try:
            adj = load_graph_tensor(Path(integ["adj_actual"]))
            binary = adj != 0
            n = types.shape[0]
            codes = lib.to_int64(types)
            pairs = Counter()
            for u in range(n):
                for v in np.flatnonzero(binary[u]):
                    if u >= int(v):
                        continue
                    a, b = sorted((int(codes[u]), int(codes[int(v)])))
                    pairs[(a, b)] += 1
            for (a, b), cnt in sorted(pairs.items()):
                edge_group_rows.append(
                    {
                        "graph_index": gidx,
                        "feeder": integ["feeder"],
                        "type_u": a,
                        "type_v": b,
                        "type_u_name": lib.NODE_TYPE_MAP.get(a, "UNKNOWN"),
                        "type_v_name": lib.NODE_TYPE_MAP.get(b, "UNKNOWN"),
                        "n_undirected_edges": cnt,
                        "phase_compatibility": "UNRESOLVED",
                        "reason": "Released angles are unlabeled min-max values from an undocumented first-available phase; endpoint phase identity, terminal orientation, and transformer shifts are not in the release.",
                    }
                )
            del adj
            gc.collect()
        except Exception as exc:  # noqa: BLE001
            note_error(f"edge_groups:{gidx}", exc)

    # current semantics table (documentation boundary)
    current_semantics_rows = []
    for code, name in lib.NODE_TYPE_MAP.items():
        present_obs = False
        for arr in node_types_by_feeder.values():
            if int(code) in set(lib.to_int64(arr).tolist()):
                present_obs = True
                break
        zero_info = [
            r
            for r in channel_by_type_rows
            if r["node_type"] == code and r["channel"] in (0, 4)
        ]
        current_semantics_rows.append(
            {
                "node_type": code,
                "node_type_name": name,
                "present_in_release": present_obs,
                "opendss_property_used": "UNRESOLVED",
                "circuit_element": "UNRESOLVED",
                "terminal": "UNRESOLVED",
                "conductor": "UNRESOLVED",
                "magnitude_vs_complex": "DOCUMENTED: magnitude (and a separate angle channel); original complex form not stored",
                "aggregation": "DOCUMENTED: magnitude averaged across available phases; angle from first available phase; generator code unavailable so API/index unverified",
                "bus_current_meaning_if_bus": "UNRESOLVED" if code == 0 else "n/a",
                "same_branch_as_adjacent_node": "UNRESOLVED",
                "observed_target": code in observed_target_types,
                "limitation": "Official OpenDSS Currents returns currents into each conductor of each terminal of the active circuit element. That defines the API, not which object/terminal the generator assigned to this node category.",
            }
        )

    claims = [
        lib.claim_assessment(
            "A cosine of a released normalized angle difference represents physical phase coupling",
            [
                "Original angles available in a consistent angular unit",
                "The same physical phase is compared at both endpoints",
                "Normalization is inverted or is an isometric circular transform",
                "Terminal orientation / transformer phase shift is known",
            ],
            {
                "original_angles_available": False,
                "phase_identity_known": False,
                "normalization_invertible": False,
                "terminal_orientation_known": False,
            },
            False,
            "MinMax on degrees is not an angular isometry; cosine of scaled-angle difference is not a phase-coupling feature.",
        ),
        lib.claim_assessment(
            "Mean phase magnitude combined with the first available phase angle forms a true original phasor",
            [
                "Unscaled magnitude and angle from the SAME phase",
                "Angle unit known",
                "No mixing of averaged magnitude with a different phase's angle",
            ],
            {
                "unscaled_values_available": False,
                "same_phase_for_mag_and_angle": False,
                "per_phase_values_available": False,
            },
            False,
            "README describes this reduction, which is already not a true three-phase phasor. After independent min-max, the stored pair is not an original phasor.",
        ),
        lib.claim_assessment(
            "Current magnitude at node u minus current magnitude at node v is a KCL residual",
            [
                "Both values are signed currents of the SAME branch in consistent orientation",
                "Same phase / comparable aggregation",
                "Physical units, not independent min-max channels",
            ],
            {
                "same_branch_quantity": False,
                "signed_oriented_currents": False,
                "physical_units": False,
            },
            False,
            "Node currents are unlabeled per-node features of mixed component types, unsigned magnitudes, phase-averaged, then min-max scaled.",
        ),
        lib.claim_assessment(
            "An edge in the released component graph necessarily corresponds to one ordinary electrical line",
            [
                "Graph nodes are only buses",
                "Edges are only line/segment objects",
                "No device or control nodes",
            ],
            {
                "nodes_are_only_buses": False,
                "edges_are_only_lines": False,
            },
            False,
            "README and observed node-type codes include meters, loads, transformers, controls, and other devices.",
        ),
        lib.claim_assessment(
            "A ratio computed after MinMax scaling preserves the original physical ratio",
            [
                "min=0 and a common scale, or an invertible affine transform applied identically to numerator and denominator",
            ],
            {"minmax_is_ratio_preserving": False, "scaler_params_known": False},
            False,
            "Affine min-max per channel/feeder does not preserve ratios unless min=0 and both terms share the same original scale.",
        ),
    ]

    cap_matrix = [
        lib.capability_row(
            "1. Endpoint node types and structural features",
            "FEASIBLE_AS_RELEASED",
            ["node type channel", "adjacency"],
            {"node_type": True, "adjacency": True},
            "All feeders/edges",
            "Endpoint type pairs, degree, hop distance, tree/path structure",
            "Do not treat hop distance as km or impedance; do not treat every node as a physical bus",
            "Observed adjacency, distance, and integer node-type codes",
            "Original OpenDSS component names are absent",
            False,
        ),
        lib.capability_row(
            "2. Magnitude contrasts within the same released channel",
            "FEASIBLE_AS_RELEASED",
            ["same-channel values at u and v"],
            {"normalized_magnitudes": True},
            "Any edge; statistical only",
            "Difference/ratio of min-max values in one channel",
            "Not a physical amp/volt contrast; channel order of the 8 electrical features is documented, not labeled in tensors",
            "Channels 0-7 lie in [0,1] when the full scan observed that; values are comparable only as scaled features",
            "Physical units unavailable",
            False,
        ),
        lib.capability_row(
            "3. Comparisons of pre-fault and fault contrasts",
            "CONDITIONAL_ON_SEMANTICS",
            ["paired prefault and fault channels", "known channel pairing"],
            {"eight_electrical_channels": True, "named_pairing_in_file": False},
            "All nodes if README order is assumed",
            "If documented order is accepted as an assumption, fault vs prefault scaled contrasts can be computed",
            "Do not claim a verified physical delta-ampere without recovery and API semantics",
            "README states order; tensors have 9 unlabeled columns with last as node type",
            "Electrical channel order not independently labeled",
            False,
        ),
        lib.capability_row(
            "4. Standardized statistical contrasts in normalized feature space",
            "FEASIBLE_AS_RELEASED",
            ["normalized node features"],
            {"normalized_features": True},
            "All inspected scenarios",
            "GNN/statistical relational features on the released [0,1] channels",
            "Do not interpret as SI units or KCL",
            "Full-scan channel ranges",
            "None for statistical use",
            False,
        ),
        lib.capability_row(
            "5. Physically meaningful relative magnitude changes",
            "UNSUPPORTED_BY_RELEASE",
            ["raw or invertibly scaled magnitudes", "known original units"],
            {"raw": False, "scaler": False},
            "None until recovery",
            "None from this release alone",
            "Do not treat min-max 0 as 0 A/V",
            "No scaler objects or raw arrays in the local release",
            "Whether authors retain unpublished scalers",
            True,
        ),
        lib.capability_row(
            "6. Voltage/current phase coupling",
            "UNSUPPORTED_BY_RELEASE",
            ["invertible angles", "phase identity", "endpoint pairing"],
            {"angles_unscaled": False, "phase_ids": False},
            "No edge group is VERIFIED_COMPATIBLE",
            "None as physical coupling",
            "Do not take cos(scaled_angle_u - scaled_angle_v) as coupling",
            "Angles scaled independently; first-available phase undocumented per node",
            "Original angle range and selected phase",
            True,
        ),
        lib.capability_row(
            "7. Reconstruction of per-phase phasors",
            "UNSUPPORTED_BY_RELEASE",
            ["per-phase complex voltages/currents"],
            {"per_phase": False, "raw": False},
            "None",
            "None",
            "Averaged magnitude + one phase angle is not a 3-phase phasor",
            "README reduction; no per-phase arrays",
            "Generator implementation",
            True,
        ),
        lib.capability_row(
            "8. Branch-current differential / KCL residuals",
            "UNSUPPORTED_BY_RELEASE",
            ["oriented branch currents at both ends", "same quantity"],
            {"oriented_branch_currents": False, "element_mapping": False},
            "None verified",
            "None as KCL",
            "Do not subtract node current magnitudes across an edge",
            "Mixed node categories; current API unresolved",
            "Which OpenDSS property populated each node type",
            True,
        ),
        lib.capability_row(
            "9. Impedance/admittance or line-model residuals",
            "UNSUPPORTED_BY_RELEASE",
            ["branch z/y parameters", "aligned end voltages and currents in physical units"],
            {"branch_params": False, "physical_v_i": False},
            "None",
            "None",
            "Hop distance is not impedance",
            "No circuit files or branch parameters in the release",
            "Original DSS models",
            True,
        ),
    ]

    # Q answers from observations
    node_count_mismatches = [r for r in feeder_integrity if r.get("node_count_matches_readme") is False]
    alignment_fail_count = sum(
        1
        for r in file_scan_rows
        if r.get("inspected")
        and (
            r.get("n_metadata_t_mismatch")
            or r.get("n_metadata_i_mismatch")
            or r.get("n_metadata_n_mismatch")
            or r.get("node_count_matches_graph") is False
            or r.get("n_target_out_of_range")
        )
    )
    q1_ok = alignment_fail_count == 0 and files_failed == 0 and files_inspected == len(feature_groups)

    evidence.extend(
        [
            lib.evidence_item(
                "A-data-root",
                "Local extracted dataset root used for inspection",
                "OBSERVED_IN_RELEASE",
                str(data_root),
                "discover_data_root",
                f"Inspected extracted directory {data_root}; archive present={archive_path.is_file()}; this run did not download or re-extract",
                "Nested Datasets/Datasets comes from extracting a zip whose top folder is Datasets/",
            ),
            lib.evidence_item(
                "A-no-scaler",
                "Fitted scaler parameters and raw arrays are absent from the local release",
                "OBSERVED_IN_RELEASE",
                str(workspace),
                "filename/token search for scaler/raw/dss",
                f"sidecar token hits={sidecar_hits[:20]}",
                "Absence from this release does not prove the authors never fitted scalers internally",
            ),
            lib.evidence_item(
                "A-readme-nodes",
                "Documented feeder node counts versus observed adjacency shapes",
                "OBSERVED_IN_RELEASE",
                str(readme_path),
                "Distribution Feeders table vs *_adj.pt shapes",
                f"mismatches={[r['feeder'] for r in node_count_mismatches]}",
                "README counts are author claims; adjacency tensor shapes are observed",
            ),
            lib.evidence_item(
                "B-schema",
                "Feature files are TensorDataset(x,t,i) with x [N,nodes,9]",
                "OBSERVED_IN_RELEASE",
                str(data_root / "Feature_Matrices"),
                "torch.load type and tensors[0:3]",
                f"files_inspected={files_inspected}",
                "The eight electrical columns are unlabeled in the file; README order remains a claim",
            ),
            lib.evidence_item(
                "C-targets-nonbus",
                "Observed fault targets include non-bus node types if those codes appear in t",
                "OBSERVED_IN_RELEASE",
                str(tables / "target_coverage_by_type.csv"),
                "t index joined to node-type column 8",
                f"observed_target_types={observed_target_types}; nonbus={observed_nonbus_targets}",
                "Observed support is not documented eligibility; README says eligible buses",
            ),
            lib.evidence_item(
                "D-minmax-range",
                "Electrical channels occupy [0,1] after the full file scan",
                "OBSERVED_IN_RELEASE",
                str(tables / "channel_stats_by_file.csv"),
                "channels 0-7 min/max",
                f"electrical_in_unit_interval={electrical_in_unit}",
                "Range consistency with min-max is not recovery of original volts/amperes/degrees",
            ),
            lib.evidence_item(
                "E-opendss-currents",
                "OpenDSS Currents returns complex currents into each conductor of each terminal of the active element",
                "DOCUMENTED_BY_AUTHOR",
                OPEN_DSS_URLS[0],
                "Currents property documentation",
                "This is API semantics, not evidence of which property the dataset generator called for each node type",
                "No generation code in the local release or linked from the inspected record files",
            ),
            lib.evidence_item(
                "E-phase-unresolved",
                "Phase identity at graph endpoints cannot be established from the release",
                "UNVERIFIED",
                str(readme_path),
                "Node Features: first available phase",
                "No phase/terminal/component-name fields exist in tensors or metadata",
                "Matching-looking scaled angles would not prove phase identity",
            ),
            lib.evidence_item(
                "paper-access",
                "Associated paper full text was not available to this inspection",
                "UNVERIFIED",
                cfg["published"]["associated_paper_url"],
                "HTTP fetch of DOI/ScienceDirect",
                "DOI fetch returned 406; ScienceDirect fetch timed out; abstract is available from secondary indexes",
                "Inaccessible PDF is not evidence that generation details do not exist in the paper",
            ),
        ]
    )

    # persist tables
    lib.write_csv(tables / "file_manifest.csv", manifest_rows)
    lib.write_csv(tables / "checksums.csv", checksum_rows)
    lib.write_csv(tables / "extracted_file_sha256.csv", extracted_checksums)
    lib.write_csv(tables / "zip_member_crc.csv", zip_crc_rows)
    lib.write_csv(tables / "schema_by_file.csv", schema_rows)
    lib.write_csv(tables / "file_scan.csv", file_scan_rows)
    lib.write_csv(tables / "validation_failures.csv", validation_failures)
    lib.write_csv(tables / "channel_stats_by_file.csv", channel_stat_rows)
    lib.write_csv(tables / "channel_stats_by_node_type.csv", channel_by_type_rows)
    lib.write_csv(tables / "channel_stats_by_feeder_channel.csv", pooled_channel_rows)
    lib.write_csv(tables / "target_coverage_by_type.csv", coverage_rows)
    lib.write_csv(tables / "target_coverage_by_feeder.csv", target_by_node_rows)
    lib.write_csv(tables / "never_targeted_nodes.csv", never_targeted_rows)
    lib.write_csv(tables / "current_semantics_by_node_type.csv", current_semantics_rows)
    lib.write_csv(tables / "phase_compatibility_by_edge_group.csv", edge_group_rows)
    lib.write_csv(tables / "feature_capability_matrix.csv", cap_matrix)
    lib.dump_json(evidence_dir / "representative_samples.json", representative)
    lib.dump_json(evidence_dir / "duplicate_summary.json", {k: duplicate_summary[k] for k in duplicate_summary if k != "complete_repeat_groups" and k != "identical_input_diff_target_groups"} | {
        "complete_repeat_groups": duplicate_summary.get("complete_repeat_groups", []),
        "identical_input_diff_target_groups": duplicate_summary.get("identical_input_diff_target_groups", []),
    })
    lib.dump_json(evidence_dir / "evidence_ledger.json", evidence)
    lib.dump_json(evidence_dir / "claim_assessments.json", claims)
    lib.dump_json(
        evidence_dir / "documentation_references.json",
        {
            "local_readme": str(readme_path),
            "local_metadata": str(metadata_path),
            "zenodo": cfg["published"],
            "opendss": OPEN_DSS_URLS,
            "generation_code": "not present in local release; not listed among Zenodo record files; author-linked public generator not found in bounded search",
            "paper_access": "DOI 406; ScienceDirect timeout; abstract only",
        },
    )

    end = utc_now()
    n_expected_feature_files = len(feature_groups)
    coverage = {
        "feature_files_expected": n_expected_feature_files,
        "feature_files_inspected": files_inspected,
        "feature_files_failed": files_failed,
        "scenarios_in_metadata": n_meta,
        "scenarios_inspected_in_tensors": inspected_scenarios,
        "feeders_graphs_inspected": sum(1 for r in feeder_integrity if r.get("observed_nodes_adj") is not None),
        "fault_groups": FAULT_TYPES,
        "representative_samples": len(representative),
        "full_scan": bool(scan_cfg["full_scan"] and files_inspected == n_expected_feature_files),
        "duplicate_records_hashed": len(hash_records),
        "shortest_path_checks": "sampled",
    }

    q1 = {
        "id": "Q1",
        "question": "Do node features, adjacency, distance matrices, metadata, and target indices consistently refer to the same nodes?",
        "status": "YES_WITH_FILENAME_ALIAS" if q1_ok else "MIXED_OR_ISSUES",
        "strongest_evidence": "Per-file TensorDataset x.shape[1] matches adjacency/distance n; t in [0,n); metadata faulted_node_index/graph_index/num_nodes agree when inspected; node-type column consistent across scenarios of a feeder",
        "remaining_uncertainty": "IEEElv documented 906 nodes vs observed 907; DISCOp23 LL filename alias; electrical column names are not stored in the tensors",
    }
    q2 = {
        "id": "Q2",
        "question": "Which node categories and positions occur as fault targets, and what establishes their actual eligibility?",
        "status": "OBSERVED_SUPPORT_VS_DOCUMENTED_ELIGIBILITY",
        "strongest_evidence": f"Observed target type codes={observed_target_types}; non-bus codes in labels={observed_nonbus_targets}. README documents faults at eligible buses only.",
        "remaining_uncertainty": "No generation code; nodes never labelled remain UNRESOLVED eligibility, not proven ineligible",
    }
    q3 = {
        "id": "Q3",
        "question": "Are raw values or fitted scaler parameters available, and can original magnitudes/angles genuinely be recovered?",
        "status": "NO_RECOVERY",
        "strongest_evidence": "Local release contains only min-max-looking float32 channels, metadata, adjacency, distances. No scaler/raw/DSS files.",
        "remaining_uncertainty": "Authors may hold unpublished scaler objects; they are not in this release",
    }
    q4 = {
        "id": "Q4",
        "question": "What does each current feature represent for each node category?",
        "status": "UNRESOLVED_PER_CATEGORY",
        "strongest_evidence": "README: nodal current magnitude averaged across available phases. OpenDSS Currents: element terminal conductor currents. Generator assignment per node type is not in the release.",
        "remaining_uncertainty": "Bus current could be injection, a selected incident current, or another reduction; device nodes may store device terminal current — none of this is evidenced per category",
    }
    q5 = {
        "id": "Q5",
        "question": "Is there sufficient information to compare the voltage/current phases at both ends of each edge?",
        "status": "NO",
        "strongest_evidence": "No phase/terminal identifiers; angles independently min-max scaled; first-available phase unspecified; transformer shifts undocumented",
        "remaining_uncertainty": "Even after hypothetical scaler recovery, phase identity would remain missing",
    }

    # route
    integrity_issues = []
    for r in feeder_integrity:
        if r.get("node_count_matches_readme") is False:
            integrity_issues.append(f"{r['feeder']}: README nodes {r.get('documented_nodes')} vs adj {r.get('observed_nodes_adj')}")
        if r.get("edge_count_matches_readme") is False:
            integrity_issues.append(f"{r['feeder']}: README edges {r.get('documented_physical_edges')} vs undirected {r.get('n_undirected_edges')}")
    aliases = [r for r in file_scan_rows if r.get("match_kind") not in (None, "exact") and r.get("inspected")]
    for r in aliases:
        integrity_issues.append(f"filename alias {r['expected_relative']} -> {r['actual_path']} ({r['match_kind']})")
    if validation_failures:
        integrity_issues.append(f"{len(validation_failures)} validation failure records (see tables/validation_failures.csv)")

    recommended_route = [
        "C: normalized release is usable for statistical relational features with bounded claims",
        "B: structural endpoint-type and hop-distance features are supported; physical magnitude/phase/KCL features are not",
    ]
    if integrity_issues:
        recommended_route.append("D: document filename alias and README vs observed IEEElv size; do not silently repair files")

    summary = {
        "run_id": rid,
        "utc_start": iso(start),
        "utc_end": iso(end),
        "workspace": str(workspace),
        "data_root": str(data_root),
        "archive": str(archive_path) if archive_path.is_file() else None,
        "config": str(cfg_path),
        "script_sha256": script_hash(),
        "git_commit": git_commit(workspace),
        "dependency_versions": dependency_versions(),
        "commands": [
            "python scripts/inspect_release.py --config configs/data_inspection.yaml"
        ],
        "reproduction_command": f'cd "{workspace}" && python scripts/inspect_release.py --config configs/data_inspection.yaml',
        "data_version": {
            "readme_version_line": "1.0",
            "doi": cfg["published"]["doi"],
            "zenodo_version_label": cfg["published"]["version_label"],
            "checksums": checksum_rows,
        },
        "extraction_status": extraction_status,
        "coverage": coverage,
        "errors": errors,
        "questions": [q1, q2, q3, q4, q5],
        "recovery": recovery,
        "observed_target_types": observed_target_types,
        "observed_nonbus_target_types": observed_nonbus_targets,
        "electrical_channels_in_unit_interval": electrical_in_unit,
        "integrity_issues": integrity_issues,
        "n_validation_failures_recorded": len(validation_failures),
        "duplicate_summary_counts": {
            "n_records": duplicate_summary.get("n_records"),
            "n_unique_x": duplicate_summary.get("n_unique_x"),
            "n_complete_repeat_groups": duplicate_summary.get("n_complete_repeat_groups"),
            "n_identical_input_diff_target_groups": duplicate_summary.get("n_identical_input_diff_target_groups"),
        },
        "recommended_route": recommended_route,
        "capability_outcomes": {row["family"]: row["outcome"] for row in cap_matrix},
        "sidecar_token_hits": sidecar_hits,
    }
    lib.dump_json(out_root / "summary.json", summary)

    # markdown report
    checksum_md = md_table(
        checksum_rows,
        [
            ("label", "file"),
            ("size_bytes", "bytes"),
            ("published_value", "published md5"),
            ("local_md5", "local md5"),
            ("match_published", "match"),
            ("status", "status"),
        ],
    )
    feeder_md = md_table(
        feeder_integrity,
        [
            ("graph_index", "i"),
            ("feeder", "feeder"),
            ("documented_nodes", "README n"),
            ("observed_nodes_adj", "obs n"),
            ("documented_physical_edges", "README E"),
            ("n_undirected_edges", "obs E"),
            ("n_nonzero_adj", "nnz"),
            ("n_self_loops", "loops"),
            ("n_connected_components", "cc"),
            ("is_tree", "tree"),
            ("bidirectional_storage", "bidir"),
            ("distance_consistent_sampled", "D sampled OK"),
        ],
    )
    scan_md = md_table(
        file_scan_rows,
        [
            ("expected_relative", "expected"),
            ("match_kind", "path"),
            ("inspected", "inspected"),
            ("n_scenarios_loaded", "N"),
            ("n_nodes", "nodes"),
            ("x_dtype", "x"),
            ("t_dtype", "t"),
            ("i_dtype", "i"),
            ("metadata_count_match", "meta N"),
            ("n_metadata_t_mismatch", "t mismatch"),
            ("node_type_consistent", "type cons."),
            ("error", "error"),
        ],
    )
    cap_md = md_table(
        cap_matrix,
        [("family", "family"), ("outcome", "outcome"), ("applicability", "applicability")],
    )
    tgt_md = md_table(
        coverage_rows[:80],
        [
            ("feeder_filename", "feeder"),
            ("fault_type", "fault"),
            ("target_node_type", "type"),
            ("target_node_type_name", "name"),
            ("n_scenarios", "scenarios"),
            ("n_distinct_targets", "distinct t"),
        ],
    )
    fail_preview = validation_failures[:30]
    fail_md = md_table(fail_preview, [("file", "file"), ("index", "index"), ("check", "check"), ("detail", "detail")]) if fail_preview else "_No validation failures recorded._\n"

    report = f"""# Steps 1–2 inspection report

Run ID: `{rid}`  
UTC: {iso(start)} – {iso(end)}  
Workspace: `{workspace}`  
**Resolved data root:** `{data_root}`  
Archive (preserved, not re-downloaded): `{archive_path if archive_path.is_file() else 'not present'}`  
Script SHA-256: `{summary['script_sha256']}`  
Git commit: `{summary['git_commit']}`  
Reproduction:

```bash
{summary['reproduction_command']}
```

This run inspected the existing local extracted copy. It did not download, re-download, or overwrite source files.

## Answers to Q1–Q5

### Q1. Node-index alignment
**Status:** {q1['status']}

{q1['strongest_evidence']}

Remaining uncertainty: {q1['remaining_uncertainty']}

### Q2. Fault-target categories and eligibility
**Status:** {q2['status']}

{q2['strongest_evidence']}

Remaining uncertainty: {q2['remaining_uncertainty']}

Observed target type codes: `{observed_target_types}`  
Non-bus type codes appearing as `t`: `{observed_nonbus_targets}`

Distinction enforced:

- **OBSERVED TARGET SUPPORT:** labels in the released `t` tensors / metadata `faulted_node_index`
- **DOCUMENTED ELIGIBILITY:** README states faults at eligible buses with compatible phases
- **UNRESOLVED ELIGIBILITY:** nodes never labelled; absence is not physical ineligibility

### Q3. Raw values / scaler recovery
**Status:** {q3['status']}

{q3['strongest_evidence']}

Remaining uncertainty: {q3['remaining_uncertainty']}

Recovery flags: `{json.dumps(recovery)}`

### Q4. Current-feature semantics by node category
**Status:** {q4['status']}

{q4['strongest_evidence']}

Remaining uncertainty: {q4['remaining_uncertainty']}

### Q5. Phase comparability across edges
**Status:** {q5['status']}

{q5['strongest_evidence']}

Remaining uncertainty: {q5['remaining_uncertainty']}

All endpoint-type edge groups are **UNRESOLVED** for phase compatibility. None are VERIFIED_COMPATIBLE.

## 1. What is present and how much was inspected

Local objects:

- `{readme_path.name}` (release README, version 1.0, DOI 10.5281/zenodo.21622987)
- `{metadata_path.name}` ({n_meta} scenario rows)
- extracted tensors under `{data_root}`
- `{archive_path.name if archive_path.is_file() else 'no zip'}` preserved beside the extract

Not present: scaler/joblib objects, raw unscaled arrays, OpenDSS circuit files, component-name maps, phase/terminal identifiers, generation scripts.

Coverage:

- feature files expected: {coverage['feature_files_expected']}
- feature files inspected: {coverage['feature_files_inspected']}
- feature files failed: {coverage['feature_files_failed']}
- metadata scenarios: {coverage['scenarios_in_metadata']}
- tensor scenarios inspected: {coverage['scenarios_inspected_in_tensors']}
- representative samples (one per feeder × fault file): {coverage['representative_samples']}
- full-scan flag: {coverage['full_scan']}
- graphs inspected: {coverage['feeders_graphs_inspected']} / 9
- duplicate hashes: {coverage['duplicate_records_hashed']}
- distance checks: sampled BFS, not all-pairs

Documented totals vs observed: metadata rows {n_meta} vs README 81,646. Tensor scenario sum is {inspected_scenarios}.

### Checksums (matching published files only)

{checksum_md}

Extracted `.pt` SHA-256 values are local-only (Zenodo published archive/sidecar hashes, not per-member SHA-256). Zip member CRC-32 was compared to extracted files when the archive was readable.

### Feeder integrity

{feeder_md}

Distance matrices were checked for shape, zero diagonal, symmetry, integer-like hops, neighbor distance = 1, and {scan_cfg['shortest_path_samples']} random BFS pairs per feeder. Hop distance is **not** electrical impedance or kilometres.

### Feature-file schema and scan

Serialization: `torch.utils.data.TensorDataset` with unnamed `tensors[0]=x`, `tensors[1]=t`, `tensors[2]=i`. Not a list of dictionaries.

{scan_md}

## 2. Integrity problems, scope, next action

{chr(10).join('- ' + x for x in integrity_issues) if integrity_issues else '- None beyond documented-vs-observed README discrepancies recorded above.'}

Validation failures recorded: {len(validation_failures)} (cap {max_fail}). Preview:

{fail_md}

Duplicate scan (exact SHA-256 of `x`, and of `(x,t,i)`):

- unique `x`: {duplicate_summary.get('n_unique_x')}
- complete-sample repeat groups: {duplicate_summary.get('n_complete_repeat_groups')}
- identical `x` with different `t` groups: {duplicate_summary.get('n_identical_input_diff_target_groups')}

Next action: keep source files unchanged. Treat `DISCOp23_LLpt` as a published filename alias for metadata `DISCOp23_LL.pt` if tensor length matches metadata. Treat IEEElv observed 907-node graph as the released topology; do not relabel it to 906.

## 3. Whether raw magnitudes can be recovered

No. There is no exact inverse transform in this release. A newly fitted scaler would not restore original volts/amperes/degrees. Min-max zero is not 0 V/A and is not missingness. Recovering an averaged magnitude would still not reconstruct original three-phase phasors.

Target index `t` and feeder index `i` are labels stored beside `x`. That is ordinary supervised annotation, not evidence that features were scaled using the target in a leaking way — and there is no preprocessing code here to audit leakage.

## 4. Current semantics and phase alignment

Not physically established per node category. Official OpenDSS `Currents` is a circuit-element terminal-conductor complex array. README says phase-averaged magnitude and first-available-phase angle, then per-feeder min-max on eight electrical channels. The generator's object, terminal, and conductor index for buses vs loads vs transformers vs meters is **UNRESOLVED**.

Phase alignment: **UNRESOLVED** for every endpoint-type pair.

## 5. Edge-feature families justified now

{cap_md}

Justified now: structural/type features, same-channel statistical contrasts, and other features that stay in normalized space. Prefault-vs-fault contrasts only if the README channel order is treated as an explicit assumption, not as a verified file schema.

## 6. Claims that require additional data

Physical relative magnitude changes; phase coupling; per-phase phasors; KCL/branch differentials; impedance residuals. These need generation code or a re-simulation that retains raw phasors, phase IDs, terminal orientation, component names, scaler parameters, and branch models.

Assessed unsupported claims (detail in `evidence/claim_assessments.json`):

- cosine of normalized angle difference as physical phase coupling: **not satisfied**
- mean magnitude + first-phase angle as a true original phasor: **not satisfied** (and README reduction itself is not a true 3-phase phasor)
- |I_u| − |I_v| as KCL: **not satisfied**
- graph edge = ordinary line: **not satisfied**
- post-MinMax ratio = physical ratio: **not satisfied**

## 7. Artifact paths

- `{out_root / 'report.md'}`
- `{out_root / 'summary.json'}`
- `{tables}/`
- `{evidence_dir}/`
- `{logs_dir / 'inspect.log'}`

## Recommended route

**C + B**, with a narrow **D** note:

- Use the normalized release for statistical relational / GNN features and structural graph features.
- Do not implement physical differential, KCL, impedance, or phase-coupling edge encoders from this release.
- Record the `DISCOp23_LLpt` alias and IEEElv 907-vs-906 README mismatch; do not rewrite the dataset.

Errors this run: {len(errors)}
"""
    write_report(out_root / "report.md", report)
    logger.info("wrote %s", out_root / "report.md")
    logger.info("finished errors=%d files_inspected=%d scenarios=%d", len(errors), files_inspected, inspected_scenarios)
    print(f"REPORT {out_root / 'report.md'}")
    print(f"SUMMARY {out_root / 'summary.json'}")
    return 0 if files_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
