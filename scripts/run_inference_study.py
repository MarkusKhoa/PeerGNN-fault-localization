#!/usr/bin/env python3
"""Benchmark saved Row 2 checkpoints and evaluate sensitivity to simulated noise."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.inference_study import run_inference_study  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("latency", "noise", "all"), default="all")
    parser.add_argument("--smoke", action="store_true", help="Use seed 42 and eight scenarios per feeder.")
    parser.add_argument("--out", type=Path, help="Use a new directory for this run's artifacts.")
    parser.add_argument("--robustness-run", type=Path, help="Training directory containing the four ablation variants.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = "robustness_ablation" if args.robustness_run else "inference_study"
    out = args.out or REPO_ROOT / "reports" / folder / run_id
    run_inference_study(REPO_ROOT, out, mode=args.mode, smoke=args.smoke, robustness_run=args.robustness_run)
    print(out.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
