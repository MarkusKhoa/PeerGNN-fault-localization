#!/usr/bin/env python3
"""Build the Chen evaluation protocol report. Does not train models."""

from __future__ import annotations

import argparse
import gc
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.filters import bus_only_mask, drop_lll_copies_of_llg, ieee37_type_vectors_permuted  # noqa: E402
from data.graphs import load_feeder_graph, published_distance_disagrees_with_hops, save_hop_matrix  # noqa: E402
from data.loaders import load_scenario_batch  # noqa: E402
from data.paths import require_data_root  # noqa: E402
from data.splits import SplitSpec, load_split_specs  # noqa: E402
from inspection.integrity import dump_json, write_csv  # noqa: E402

LOCKED_METRIC_DEFINITIONS = [
    {"metric": "top1", "definition": "True node is the highest-scoring node."},
    {"metric": "top3", "definition": "True node is among the three highest-scoring nodes."},
    {"metric": "top5", "definition": "True node is among the five highest-scoring nodes."},
    {"metric": "f1_weighted", "definition": "Support-weighted F1 of argmax node id vs true node id."},
    {"metric": "bbe_hops", "definition": "BFS hop distance on undirected A from argmax to the true node."},
    {"metric": "bbe_norm", "definition": "bbe_hops divided by the feeder diameter."},
    {"metric": "wbe_hops", "definition": "Expected hop distance under softmax(scores) to the true node."},
    {"metric": "wbe_norm", "definition": "wbe_hops divided by the feeder diameter."},
    {"metric": "coverage_at_r", "definition": "Fraction of scenarios with bbe_hops <= r for r in {1,2,3,5}."},
]


def utc_now() -> datetime:
    """Current UTC time with tzinfo."""

    return datetime.now(timezone.utc)


def run_id_from(stamp: datetime) -> str:
    """Compact UTC run id used as the report folder name."""

    return stamp.strftime("%Y%m%dT%H%M%SZ")


def load_protocol(path: Path) -> dict[str, Any]:
    """Load configs/protocol.yaml."""

    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def setup_logger(log_path: Path) -> logging.Logger:
    """Log to the report folder and stdout."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("run_protocol")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def summarize_feature_file(
    data_root: Path,
    feeder: str,
    fault_type: str,
    *,
    bus_type: int,
) -> dict[str, Any]:
    """Load one TensorDataset once and return counts (no tensors retained)."""

    batch = load_scenario_batch(data_root, feeder, fault_type)
    bus = bus_only_mask(batch, bus_type=bus_type)
    summary = {
        "feeder": feeder,
        "fault_type": fault_type,
        "n_scenarios": batch.n_scenarios,
        "n_nodes": batch.n_nodes,
        "n_bus_only": int(bus.keep.sum()),
        "n_dropped_bus_only": bus.n_dropped,
        "source_path": str(batch.source_path),
    }
    del batch
    gc.collect()
    return summary


def count_split(
    spec: SplitSpec,
    summaries: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join a split spec to per-file scenario counts."""

    rows: list[dict[str, Any]] = []
    for role, feeders in (("train", spec.train_feeders), ("test", spec.test_feeders)):
        for feeder in feeders:
            for fault_type in spec.fault_types:
                summary = summaries[(feeder, fault_type)]
                rows.append(
                    {
                        "split": spec.name,
                        "role": role,
                        "feeder": feeder,
                        "fault_type": fault_type,
                        "n_scenarios": summary["n_scenarios"],
                        "n_nodes": summary["n_nodes"],
                        "n_bus_only": summary["n_bus_only"],
                        "n_dropped_bus_only": summary["n_dropped_bus_only"],
                    }
                )
    return rows


def write_report(path: Path, body: str) -> None:
    """Write report.md."""

    path.write_text(body, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Lock Chen 2026 splits, hops, and metrics (no training)")
    parser.add_argument("--config", default="configs/protocol.yaml")
    parser.add_argument("--workspace", default=None)
    args = parser.parse_args()

    started = utc_now()
    run_id = run_id_from(started)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        cwd_candidate = Path.cwd() / config_path
        config_path = cwd_candidate.resolve() if cwd_candidate.is_file() else (REPO_ROOT / config_path).resolve()
    protocol = load_protocol(config_path)
    if args.workspace:
        workspace = Path(args.workspace).resolve()
    else:
        raw_workspace = str(protocol.get("workspace_root", ".")).strip()
        workspace = REPO_ROOT if raw_workspace in {".", ""} else Path(raw_workspace).resolve()
    data_root = require_data_root(workspace, protocol["data"]["extracted_candidates"])
    out_root = workspace / protocol["outputs"]["reports_dir"] / run_id
    tables = out_root / "tables"
    evidence_dir = out_root / "evidence"
    logs_dir = out_root / "logs"
    hops_dir = tables / "hops"
    for folder in (tables, evidence_dir, logs_dir, hops_dir):
        folder.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(logs_dir / "protocol.log")
    logger.info("run_id=%s workspace=%s data_root=%s", run_id, workspace, data_root)

    specs = load_split_specs(protocol)
    bus_type = int(protocol["filters"]["node_type_bus"])
    needed: set[tuple[str, str]] = set()
    for spec in specs:
        for feeder in (*spec.train_feeders, *spec.test_feeders):
            for fault_type in spec.fault_types:
                needed.add((feeder, fault_type))
    summaries: dict[tuple[str, str], dict[str, Any]] = {}
    for feeder, fault_type in sorted(needed):
        logger.info("counting %s %s", feeder, fault_type)
        summaries[(feeder, fault_type)] = summarize_feature_file(
            data_root, feeder, fault_type, bus_type=bus_type
        )
    count_rows: list[dict[str, Any]] = []
    for spec in specs:
        logger.info("mapping split %s", spec.name)
        count_rows.extend(count_split(spec, summaries))

    feeders = sorted({row["feeder"] for row in count_rows})
    graph_rows: list[dict[str, Any]] = []
    for feeder in feeders:
        logger.info("BFS hops on A for %s", feeder)
        graph = load_feeder_graph(data_root, feeder)
        disagrees = published_distance_disagrees_with_hops(data_root, feeder, graph.hops)
        graph_rows.append(
            {
                "feeder": feeder,
                "n_nodes": graph.n_nodes,
                "diameter_bfs_A": graph.diameter,
                "hop_source": "bfs_on_undirected_A",
                "published_D_disagrees_with_hops": disagrees,
            }
        )
        if protocol["outputs"].get("write_hop_matrices", True):
            save_hop_matrix(hops_dir / f"{feeder}_hops_bfs_A.npz", graph.hops)
        del graph
        gc.collect()

    twin_dropped = None
    if protocol["filters"].get("drop_epri_ckt5_llg_lll_twins", True):
        logger.info("counting EPRIckt5 LLG/LLL twins")
        llg = load_scenario_batch(data_root, "EPRIckt5", "LLG")
        lll = load_scenario_batch(data_root, "EPRIckt5", "LLL")
        twin = drop_lll_copies_of_llg(llg, lll)
        twin_dropped = {
            "llg_n": llg.n_scenarios,
            "lll_n": lll.n_scenarios,
            "lll_dropped_as_twins": twin.n_dropped,
            "lll_kept": int(twin.keep.sum()),
        }
        del llg, lll
        gc.collect()

    ieee37_note = {
        "in_chen_table2_splits": False,
        "isolate_flag": bool(protocol["filters"].get("isolate_ieee37_types", True)),
        "types_permuted_slg_vs_ll": None,
    }
    try:
        slg = load_scenario_batch(data_root, "IEEE37", "SLG")
        ll = load_scenario_batch(data_root, "IEEE37", "LL")
        ieee37_note["types_permuted_slg_vs_ll"] = ieee37_type_vectors_permuted(slg.node_types, ll.node_types)
        ieee37_note["n_nodes_observed"] = slg.n_nodes
        del slg, ll
    except FileNotFoundError as exc:
        logger.warning("IEEE37 not loaded: %s", exc)

    ieeelv_nodes = next((row["n_nodes"] for row in graph_rows if row["feeder"] == "IEEElv"), None)

    write_csv(tables / "split_counts.csv", count_rows)
    write_csv(tables / "graph_hops.csv", graph_rows)
    write_csv(tables / "metric_definitions.csv", LOCKED_METRIC_DEFINITIONS)
    dump_json(evidence_dir / "twin_filter.json", twin_dropped)
    dump_json(evidence_dir / "ieee37_types.json", ieee37_note)
    dump_json(
        out_root / "summary.json",
        {
            "run_id": run_id,
            "status": "PROTOCOL_LOCKED",
            "trained": False,
            "data_root": str(data_root),
            "hop_source": "bfs_on_undirected_A",
            "never_use_published_D": True,
            "ieeelv_observed_nodes": ieeelv_nodes,
            "n_split_count_rows": len(count_rows),
            "twin_filter": twin_dropped,
            "ieee37": ieee37_note,
            "scaler_default": protocol["scaler"]["default_mode"],
            "metrics": protocol["metrics"],
        },
    )
    report = "\n".join(
        [
            "# Chen 2026 protocol lock",
            "",
            f"Run `{run_id}`. No models trained.",
            "",
            "Hops are BFS on undirected `A`. Published `D` is not used as hop distance.",
            f"IEEE LV observed nodes: {ieeelv_nodes} (README lists 906).",
            f"EPRIckt5 LLL twins dropped: {None if twin_dropped is None else twin_dropped['lll_dropped_as_twins']}.",
            f"IEEE37 SLG vs LL type permutation: {ieee37_note['types_permuted_slg_vs_ll']}.",
            "IEEE37 is not in Chen Table 2 Rows 2–5; isolate flag is recorded for mixed-fault work.",
            "",
            "Metrics locked: Top-1/3/5, weighted F1, BBE/WBE hops and diameter-normalized, coverage at r in {1,2,3,5}.",
            "Scaler default: as_released. Derived modes exist as APIs only.",
            "",
        ]
    )
    write_report(out_root / "report.md", report)
    logger.info("wrote %s", out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
