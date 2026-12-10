"""Verify the denoiser's identity condition on every clean event before reusing clean scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_paper_noise import REPORTS, SPLITS, METRICS, load_test_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--rows", type=int, choices=(3,4,7,8,9), nargs="+", required=True)
    args = parser.parse_args()
    for row in args.rows:
        cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text())
        ds, _ = load_test_dataset(REPORTS.parent, SPLITS[row])
        cache = ds.feeder_cache(cohort["feeder"], cohort["fault"])
        n = len(cache.batch.targets)
        max_count = 0
        for start in range(0, n, 32):
            x = cache.batch.features[start:start+32, :, :8]
            if not np.isfinite(x).all():
                raise ValueError("Non-finite clean features")
            count = (np.maximum(-x, x-1) > 1e-6).sum(axis=1)
            max_count = max(max_count, int(count.max()))
        if max_count >= 12:
            raise ValueError(f"Row {row} requires full replay, max tail count {max_count}")
        rows = []
        for seed in (42,123,456):
            checkpoint = args.run/f"peer_linear_row{row}/seed_{seed}/summary.json"
            saved = json.loads(checkpoint.read_text())
            m = saved["metrics"]
            if (m["n_scenarios"] != n or saved["split"] != SPLITS[row] or saved["seed"] != seed
                    or saved["test_feeders"] != [cohort["feeder"]]):
                raise ValueError("Clean cohort differs from archived scores")
            rows.append(dict(row=row, condition="clean_full", seed=seed, n_test=n,
                             max_tail_count=max_count, checkpoint=str(checkpoint), **{k:m[k] for k in METRICS}))
        out = REPORTS/f"peer_noise_transfer/linear_denoised/row{row}_clean_full.csv"
        pd.DataFrame(rows).to_csv(out.with_suffix(".tmp"),index=False)
        out.with_suffix(".tmp").replace(out)
        print(row,n,max_count,flush=True)


if __name__ == "__main__":
    main()
