"""Replay difficult noise cohorts with event-level ranks for paired failure analysis."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_paper_noise import (Source, PEER, REPORTS, SPLITS, TRAIN_SEEDS, add_measurement_noise,
                             checkpoint_sources, gaussian_noise, load_test_dataset, noise_rms)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", nargs=3, metavar=("ROW","MODEL","SEED"))
    parser.add_argument("--linear-run", type=Path)
    parser.add_argument("--row", type=int, choices=(4,7,8,9))
    parser.add_argument("--device", choices=("cpu","cuda"))
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(2)
    root = REPORTS / "peer_noise_transfer/events"
    root.mkdir(parents=True, exist_ok=True)
    for row, rivals in [(7, ["GraphSAGE f43", "GGNN f43"]), (8, ["GAT f43", "GraphSAGE f43"]), (4, ["GAT raw9", "GraphSAGE f43"]), (9, ["GAT f43", "GraphSAGE f43","GGNN f43"])]:
        if (args.row and args.row != row) or (args.replay and int(args.replay[0]) != row):
            continue
        cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text())
        dataset, _ = load_test_dataset(REPORTS.parent, SPLITS[row])
        cache = dataset.feeder_cache(cohort["feeder"], cohort["fault"])
        indices = np.array(cohort["indices"])
        batch = cache.batch
        edges = cache.edge_index.to(device)
        rms = noise_rms(cache, indices, device)
        if args.linear_run:
            sources = [Source("PeerGNN linear", seed, args.linear_run / f"peer_linear_row{row}/seed_{seed}/summary.json",
                              REPORTS / "peer_noise_transfer/configs") for seed in TRAIN_SEEDS]
        else:
            sources = [s for s in checkpoint_sources(row, REPORTS / "paper_noise/training/20261127T055843Z") if s.model in [PEER, *rivals]]
        for source in sources:
            path = root / f"row{row}_{source.model}_{source.seed}.csv"
            if args.replay and [str(row), source.model, str(source.seed)] != args.replay:
                continue
            if path.exists() and not args.replay:
                continue
            encode = source.load(device)
            frames = []
            width = min(128, max(1, 360_000 // batch.n_nodes))
            for offset in range(0, len(indices), width):
                chunk = indices[offset:offset+width]
                clean = torch.as_tensor(batch.features[chunk], device=device)
                target = batch.targets[chunk]
                for draw in cohort["noise_seeds"]:
                    noise = np.concatenate([gaussian_noise((1,batch.n_nodes,8),seed=draw,feeder_index=int(batch.feeder_index[0]),start=int(i)) for i in chunk])
                    for level in cohort["snr_db"]:
                        x = add_measurement_noise(clean, torch.from_numpy(noise).to(device), rms * 10**(-level/20))
                        scores = encode(x, edges)
                        pred = scores.argmax(axis=1)
                        ranks = 1 + (scores > scores[np.arange(len(chunk)),target,None]).sum(axis=1)
                        frames.append(pd.DataFrame(dict(scenario=chunk,target=target,predicted=pred,rank=ranks,db=level,draw=draw,hops=cache.graph.hops[pred,target])))
            pd.concat(frames).to_csv(path.with_suffix(".tmp"),index=False)
            path.with_suffix(".tmp").replace(path)
            print(path.name,flush=True)


if __name__ == "__main__":
    main()
