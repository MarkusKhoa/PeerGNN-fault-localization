"""Score PeerGNN with a clean pass and paired opposite Gaussian perturbations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_paper_noise import REPORTS, SPLITS, Source, load_test_dataset, noise_rms, score
from models.proposed.peer_snapshot_denoise import denoise_snapshot


class SmoothedSource:
    def __init__(self, source, sensor_policy=False):
        self.source = source
        self.summary = source.summary
        self.sensor_policy = sensor_policy

    def load(self, device):
        encode = self.source.load(device)
        directions = {}

        def smooth(x, edges):
            shape = tuple(x.shape[1:2]) + (8,)
            if shape not in directions:
                rng = torch.Generator(device=device).manual_seed(5081)
                directions[shape] = torch.randn(shape, generator=rng, device=device, dtype=x.dtype)
            rms = x[..., :8].square().mean(dim=1, keepdim=True).sqrt()
            delta = .01 * rms * directions[shape]
            noisy = x.clone()
            noisy[..., :8] = x[..., :8] + delta
            scores = encode(noisy, edges) + encode(x, edges)
            noisy[..., :8] = x[..., :8] - delta
            return (scores + encode(noisy, edges)) / 3

        if not self.sensor_policy:
            return smooth

        def apply_sensor_policy(x, edges):
            electrical = x[..., :8]
            # The released clean features are min-max scaled. Require a tail
            # large enough to estimate noise using the snapshot denoiser.
            outside = (electrical < -1e-6) | (electrical > 1+1e-6)
            contaminated = (outside.sum(dim=1) >= 12).any(dim=1)
            clean_ids = (~contaminated).nonzero().flatten()
            noisy_ids = contaminated.nonzero().flatten()
            result = np.empty(tuple(x.shape[:2]), dtype=np.float32)
            if len(clean_ids):
                result[clean_ids.cpu().numpy()] = smooth(x[clean_ids], edges)
            if len(noisy_ids):
                restored = np.stack([denoise_snapshot(event) for event in x[noisy_ids].cpu().numpy()])
                result[noisy_ids.cpu().numpy()] = encode(torch.from_numpy(restored).to(device), edges)
            return result

        return apply_sensor_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--row", required=True, type=int, choices=SPLITS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sensor-policy", action="store_true")
    args = parser.parse_args()
    study = REPORTS/"peer_noise_transfer"
    out = study/("sensor_policy_linear" if args.sensor_policy else "smoothed_linear")
    out.mkdir(exist_ok=True)
    row, seed = args.row, args.seed
    train_row = 4 if row in (2, 6) else row
    checkpoint = args.run / f"peer_linear_row{train_row}/seed_{seed}/summary.json"
    bundle = SmoothedSource(Source("PeerGNN linear", seed, checkpoint, study/"configs"), args.sensor_policy)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    ds, _ = load_test_dataset(REPORTS.parent, SPLITS[row])
    cohort = json.loads((REPORTS/f"paper_noise/results/cohort_row{row}.json").read_text())
    cache = ds.feeder_cache(cohort["feeder"], cohort["fault"])
    ids = np.asarray(cohort["indices"])
    results = list(score(bundle, cache, ids, device, cohort["noise_seeds"], noise_rms(cache,ids,device)))
    full = next(score(bundle, cache, np.arange(len(cache.batch.targets)), device, [], None))
    results.append(dict(full, condition="clean_full"))
    path = out/f"row{row}_{seed}.csv"
    pd.DataFrame(results).assign(row=row, seed=seed).to_csv(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
