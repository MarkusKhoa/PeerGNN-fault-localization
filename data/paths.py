"""Resolve the read-only Chen release root and tensor aliases."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from inspection.integrity import ResolvedFile, discover_data_root, resolve_expected_file


def require_data_root(workspace: Path, candidates: Sequence[str]) -> Path:
    """Return the extracted tensor root or raise if it cannot be found."""

    found = discover_data_root(workspace, candidates)
    if found is None:
        raise FileNotFoundError(
            f"No Feature_Matrices/Adjacency_Matrices root under {workspace} "
            f"from candidates {list(candidates)}"
        )
    return found


def resolve_release_file(data_root: Path, expected_relative: str) -> Path:
    """Resolve a release path, including the DISCOp23_LLpt alias."""

    resolved: ResolvedFile = resolve_expected_file(data_root, expected_relative)
    if resolved.actual_path is None:
        tried = ", ".join(resolved.candidates_tried) or expected_relative
        raise FileNotFoundError(f"Missing {expected_relative} under {data_root} (tried {tried})")
    return resolved.actual_path


def adjacency_relative(feeder: str) -> str:
    """Relative path of the feeder adjacency tensor."""

    return f"Adjacency_Matrices/{feeder}_adj.pt"


def distance_relative(feeder: str) -> str:
    """Relative path of the published distance tensor (audit only; not hops)."""

    return f"Distance_Matrices/{feeder}_dist.pt"


def feature_relative(feeder: str, fault_type: str) -> str:
    """Relative path of the (x, t, i) feature tensor for one fault type."""

    return f"Feature_Matrices/{fault_type}/{feeder}_{fault_type}.pt"
