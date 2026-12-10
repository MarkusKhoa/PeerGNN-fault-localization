"""Evaluate an equal-weight logit ensemble of matching periodic and linear PeerGNN seeds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_paper_noise import PEER, REPORTS, SPLITS, Source, checkpoint_sources, load_test_dataset, noise_rms, score
from models.proposed.peer_snapshot_denoise import denoise_snapshot


class EmbeddingEnsemble:
    def __init__(self, linear, periodic, denoise=False):
        self.linear = linear
        self.periodic = periodic
        self.summary = linear.summary
        self.denoise = denoise

    def load(self, device):
        linear = self.linear.load(device)
        periodic = self.periodic.load(device)

        def encode(x, edges):
            if self.denoise:
                restored = np.stack([denoise_snapshot(event) for event in x.cpu().numpy()])
                x = torch.from_numpy(restored).to(device)
            return 0.5 * (linear(x, edges) + periodic(x, edges))

        return encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--rows", nargs="+", required=True, type=int, choices=SPLITS)
    parser.add_argument("--denoise", action="store_true")
    args = parser.parse_args()
    study = REPORTS / "peer_noise_transfer"
    dest = study / ("denoised_ensemble" if args.denoise else "embedding_ensemble")
    dest.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    for row in args.rows:
        ds, _ = load_test_dataset(REPORTS.parent, SPLITS[row])
        cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text())
        cache = ds.feeder_cache(cohort["feeder"], cohort["fault"])
        ids = np.asarray(cohort["indices"])
        rms = noise_rms(cache, ids, device)
        train_row = 4 if row in (2, 6) else row
        for periodic in checkpoint_sources(row, REPORTS / "paper_noise/training/20261127T055843Z"):
            if periodic.model != PEER:
                continue
            seed = periodic.seed
            path = dest / f"row{row}_{seed}.csv"
            if path.exists():
                continue
            checkpoint = args.run / f"peer_linear_row{train_row}/seed_{seed}/summary.json"
            linear = Source("PeerGNN linear", seed, checkpoint, study / "configs")
            bundle = EmbeddingEnsemble(linear, periodic, args.denoise)
            results = list(score(bundle, cache, ids, device, cohort["noise_seeds"], rms))
            full_ids = np.arange(len(cache.batch.targets))
            full = next(score(bundle, cache, full_ids, device, [], None))
            results.append(dict(full, condition="clean_full"))
            frame = pd.DataFrame(results).assign(seed=seed, row=row)
            frame.to_csv(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
            print(path.name, flush=True)


if __name__ == "__main__":
    main()
