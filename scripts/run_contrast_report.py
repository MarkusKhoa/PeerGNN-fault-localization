#!/usr/bin/env python3
"""Build the ContrastGnn Table 2 report (tables, figures, error analysis) from existing run folders. No training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from eval.contrast_report import build_contrast_report  # noqa: E402
from eval.figure_jobs import run_id_now  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", default="reports/step04_train", help="Folder holding the step04 run folders.")
    parser.add_argument("--out", default=None, help="Output folder. Defaults to reports/contrast_table2/<utc run id>.")
    parser.add_argument("--fresh", default=None, help="Folder with fresh_feeder_checks.json (reports/fresh_feeders/<run id>).")
    args = parser.parse_args()
    reports = (REPO_ROOT / args.reports).resolve()
    out_dir = Path(args.out).resolve() if args.out else REPO_ROOT / "reports" / "contrast_table2" / run_id_now()
    records = build_contrast_report(reports, out_dir, fresh_dir=(REPO_ROOT / args.fresh).resolve() if args.fresh else None)
    print(out_dir)
    for record in records:
        print(f"  {record.stem}: {record.title}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
