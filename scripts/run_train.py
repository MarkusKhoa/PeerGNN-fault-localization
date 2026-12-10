#!/usr/bin/env python3
"""Train harness smoke or B0–B6 experiments. Thin CLI; logic lives in training/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.run import run_experiments_from_config, run_from_config  # noqa: E402


def _resolve(path: Path) -> Path:
    if path.is_absolute():
        return path
    cwd_candidate = Path.cwd() / path
    return cwd_candidate.resolve() if cwd_candidate.exists() else (REPO_ROOT / path).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="P4REST training CLI (smoke or experiment YAML)")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--experiment", action="append", default=[], help="Repeatable path to one experiment YAML")
    parser.add_argument("--experiments-dir", default=None, help="Load every YAML in this directory")
    parser.add_argument("--include-disabled", action="store_true", help="Train YAML with train: false")
    parser.add_argument("--smoke", action="store_true", help="Force the Step 3 harness smoke")
    args = parser.parse_args()
    config_path = _resolve(Path(args.config))
    experiment_paths = [_resolve(Path(item)) for item in args.experiment]
    experiments_dir = _resolve(Path(args.experiments_dir)) if args.experiments_dir else None
    if args.smoke or (not experiment_paths and experiments_dir is None):
        out_root = run_from_config(config_path, repo_root=REPO_ROOT)
    else:
        out_root = run_experiments_from_config(
            config_path,
            repo_root=REPO_ROOT,
            experiment_paths=experiment_paths or None,
            experiments_dir=experiments_dir,
            include_disabled=args.include_disabled,
        )
    print(out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
