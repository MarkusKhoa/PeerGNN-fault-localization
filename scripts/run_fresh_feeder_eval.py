#!/usr/bin/env python3
"""Score saved checkpoints on the clean confirmation feeders (EPRIckt7, IEEE37) and run the leakage guards. No training."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.figure_jobs import run_id_now  # noqa: E402
from eval.fresh_feeder import FRESH_SPLITS, run_fresh_feeder_checks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=list(FRESH_SPLITS), choices=FRESH_SPLITS)
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Restrict to these seeds (default: all seeds of each run).")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N scenarios (smoke test).")
    parser.add_argument("--no-ieee37-alt-types", action="store_true", help="Skip the IEEE37 node-type sensitivity variant.")
    parser.add_argument("--out", default=None, help="Output folder. Defaults to reports/fresh_feeders/<utc run id>.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.out).resolve() if args.out else REPO_ROOT / "reports" / "fresh_feeders" / run_id_now()
    result = run_fresh_feeder_checks(
        REPO_ROOT,
        out_dir,
        splits=tuple(args.splits),
        seeds=args.seeds,
        limit=args.limit,
        ieee37_alt_types=not args.no_ieee37_alt_types,
    )
    print(out_dir)
    print(json.dumps({"guards": result["guards"], "splits": result["splits"]}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
