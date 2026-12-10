"""Score the wide-SNR checkpoints on identical archived benchmark cohorts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_paper_noise import REPORTS, SPLITS, Source, load_test_dataset, noise_rms, score


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--row", type=int, choices=SPLITS, required=True)
    parser.add_argument("--variant", choices=("wide", "linear", "linear_wide", "signed", "device_loss", "cpu_control"), default="wide")
    parser.add_argument("--device", choices=("cpu","cuda"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--full-clean-transfer", action="store_true")
    return parser.parse_args()


def score_checkpoint(run, variant, row, seed, dataset, device):
    train_row = 4 if row in (2, 6) else row
    checkpoint = run / f"peer_{variant}_row{train_row}/seed_{seed}/summary.json"
    root = REPORTS / "peer_noise_transfer"
    source = Source(f"PeerGNN {variant}", seed, checkpoint, root / "configs")
    cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text())
    cache = dataset.feeder_cache(cohort["feeder"], cohort["fault"])
    indices = np.asarray(cohort["indices"])
    values = pd.DataFrame(score(source, cache, indices, device, cohort["noise_seeds"], noise_rms(cache, indices, device)))
    dest = run / ("noise" if variant == "wide" else f"noise_{variant}")
    dest.mkdir(exist_ok=True)
    path = dest / f"row{row}_{seed}.csv"
    staged = path.with_suffix(".tmp")
    values.assign(row=row, seed=seed, checkpoint=str(checkpoint)).to_csv(staged, index=False)
    staged.replace(path)


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(4)
    dataset, _ = load_test_dataset(REPORTS.parent, SPLITS[args.row])
    if args.full_clean_transfer:
        if args.row not in (2, 6):
            raise ValueError("Only rows 2 and 6 reuse row 4 for full clean evaluation")
        checkpoint = args.run / f"peer_{args.variant}_row4/seed_{args.seed}/summary.json"
        source = Source(f"PeerGNN {args.variant}", args.seed, checkpoint,
                        REPORTS / "peer_noise_transfer/configs")
        cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{args.row}.json").read_text())
        cache = dataset.feeder_cache(cohort["feeder"], cohort["fault"])
        indices = np.arange(len(cache.batch.targets))
        result = pd.DataFrame(score(source, cache, indices, device, [], None))
        dest = args.run / "transfer_clean"
        dest.mkdir(exist_ok=True)
        path = dest / f"{args.variant}_row{args.row}_{args.seed}.csv"
        result.assign(row=args.row, seed=args.seed, condition="clean_full", variant=args.variant,
                      n_test=len(indices), checkpoint=str(checkpoint)).to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
    else:
        score_checkpoint(args.run, args.variant, args.row, args.seed, dataset, device)


if __name__ == "__main__":
    main()
