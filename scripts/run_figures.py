#!/usr/bin/env python3
"""Build report figures from existing report tables. Does not train models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from eval.figure_jobs import run_figure_groups, run_id_now  # noqa: E402

GROUPS = ("beginner", "results", "audit", "protocol", "model", "diagnostics", "failure")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default=None, help="Repo root. Defaults to this repository.")
    parser.add_argument("--groups", nargs="+", default=["all"], choices=("all", *GROUPS))
    parser.add_argument("--chen-run", default="20261029T042653Z", help="Step 4 Chen-protocol run id.")
    parser.add_argument("--p4rest-run", default="20261028T074306Z", help="Step 4 earlier P4REST-protocol run id.")
    parser.add_argument("--audit-run", default="20261027T021609Z", help="Frozen Step 1/2 audit run id (read-only).")
    parser.add_argument("--protocol-run", default="20261028T055426Z", help="Step 3 protocol run id.")
    parser.add_argument("--sweep-run", default=None, help="Finished SweepGnn run id (needed for the diagnostics group).")
    parser.add_argument("--diag-run", default=None, help="Figure run whose tables/ hold per-scenario CSVs for B1 and SweepGnn (failure group).")
    parser.add_argument("--long-run", default=None, help="Finished 40-epoch SweepGnn run id (failure group, optional).")
    parser.add_argument("--direct-run", default=None, help="Finished SweepGnn v2 (direct channels) run id (failure group, optional).")
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve() if args.workspace else REPO_ROOT
    groups = list(GROUPS) if "all" in args.groups else list(args.groups)
    run_id = run_id_now()
    written = run_figure_groups(
        workspace,
        groups=groups,
        run_id=run_id,
        chen_run=args.chen_run,
        p4rest_run=args.p4rest_run,
        audit_run=args.audit_run,
        protocol_run=args.protocol_run,
        sweep_run=args.sweep_run,
        diag_run=args.diag_run,
        long_run=args.long_run,
        direct_run=args.direct_run,
    )
    for bucket, folder in written.items():
        print(f"{bucket}: {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
