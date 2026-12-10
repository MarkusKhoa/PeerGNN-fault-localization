"""Score frozen PeerGNN seeds with source-tested single-snapshot measurement denoising."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_paper_noise import (METRICS, PEER, REPORTS, SPLITS, Source, checkpoint_sources, gaussian_noise,
                             load_test_dataset, noise_rms, score_batch, weighted_f1)
from models.proposed.peer_snapshot_denoise import denoise_angles_from_peers, denoise_snapshot


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[7,8,4,2,3,6,9],choices=SPLITS)
    parser.add_argument("--linear-run", type=Path)
    parser.add_argument("--angle-peers", action="store_true")
    parser.add_argument("--confirm", action="store_true", help="Use separate 2027 and 2028 noise draws")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(3)
    study = REPORTS / "peer_noise_transfer"
    method = "angle_peers" if args.angle_peers else "denoised"
    dest = study / (f"linear_{method}" if args.linear_run else method)
    if args.confirm:
        dest = dest.with_name(f"{dest.name}_confirmation")
    restore = denoise_angles_from_peers if args.angle_peers else denoise_snapshot
    dest.mkdir(exist_ok=True)
    for row in args.rows:
        if args.linear_run:
            train_row = 4 if row in (2, 6) else row
            sources = [Source("PeerGNN linear", seed,
                              args.linear_run / f"peer_linear_row{train_row}/seed_{seed}/summary.json",
                              study / "configs") for seed in (42, 123, 456)]
        else:
            sources = [s for s in checkpoint_sources(row, REPORTS / "paper_noise/training/20261127T055843Z")
                       if s.model == PEER]
        models = {s.seed:s.load(device) for s in sources}
        cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text())
        dataset, _ = load_test_dataset(REPORTS.parent,SPLITS[row])
        cache = dataset.feeder_cache(cohort["feeder"],cohort["fault"])
        indices = np.asarray(cohort["indices"])
        batch = cache.batch
        edges = cache.edge_index.to(device)
        rms = noise_rms(cache,indices,device).cpu().numpy()
        levels = cohort["snr_db"] if args.confirm else [*cohort["snr_db"], None]
        noise_seeds = [2027, 2028] if args.confirm else cohort["noise_seeds"]
        for db in levels:
            for draw in (noise_seeds if db else [0]):
                path = dest / f"row{row}_{db or 'clean'}_{draw}.csv"
                if path.exists():
                    continue
                sums = {s:np.zeros(len(METRICS)) for s in models}
                predictions = {s:[] for s in models}
                for offset in range(0,len(indices),24):
                    ids = indices[offset:offset+24]
                    raw = batch.features[ids].copy()
                    if db:
                        for i, event in enumerate(ids):
                            z = gaussian_noise((1,batch.n_nodes,8),seed=draw,feeder_index=int(batch.feeder_index[0]),start=int(event))
                            raw[i,:,:8] += z[0] * (rms*10**(-db/20))
                    restored = torch.from_numpy(np.stack([restore(x) for x in raw])).to(device)
                    for seed, encode in models.items():
                        logits = encode(restored,edges)
                        result = score_batch(logits,batch.targets[ids],cache.graph.hops,cache.graph.diameter,coverage_radii=())
                        sums[seed] += len(ids)*np.array([getattr(result,m) for m in METRICS])
                        predictions[seed].append(logits.argmax(axis=1))
                rows = []
                for seed in models:
                    scores = dict(zip(METRICS,sums[seed]/len(indices)))
                    scores['f1_weighted']=weighted_f1(batch.targets[indices],np.concatenate(predictions[seed]))
                    rows.append(dict(row=row,condition=db or 'clean',seed=seed,draw=draw,**scores))
                pd.DataFrame(rows).to_csv(path.with_suffix('.tmp'),index=False)
                path.with_suffix('.tmp').replace(path)
                print(path.name,flush=True)
        del models,dataset,cache,batch


if __name__ == "__main__":
    main()
