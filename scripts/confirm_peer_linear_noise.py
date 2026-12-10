"""Confirm row 7 on fresh noise draws with unchanged checkpoints and cohort."""
import json

import numpy as np
import pandas as pd
import torch
from run_paper_noise import REPORTS, SPLITS, Source, checkpoint_sources, load_test_dataset, noise_rms, score
from argparse import ArgumentParser


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--row', type=int, choices=(7,8), default=7)
    args=parser.parse_args()
    folder=REPORTS/"peer_noise_transfer/confirmation"
    folder.mkdir(exist_ok=True)
    row=args.row
    cohort=json.loads((REPORTS/f"paper_noise/results/cohort_row{row}.json").read_text())
    sources=[s for s in checkpoint_sources(row,REPORTS/"paper_noise/training/20261127T055843Z") if s.model in {"GraphSAGE f43","GAT f43","GGNN f43"}]
    root=REPORTS/"peer_noise_transfer"
    for seed in (42,123,456):
        sources.append(Source("PeerGNN linear",seed,root/"training"/args.run/f"peer_linear_row{row}"/f"seed_{seed}"/"summary.json",root/"configs"))
    ds,_=load_test_dataset(REPORTS.parent,SPLITS[row])
    cache=ds.feeder_cache(cohort["feeder"],cohort["fault"])
    ids=np.asarray(cohort["indices"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(3)
    rms=noise_rms(cache,ids,device)
    for src in sources:
        path=folder/f"row{row}_{src.model}_{src.seed}.csv"
        if path.exists():
            continue
        result=pd.DataFrame(score(src,cache,ids,device,[2027,2028],rms)).assign(row=row,model=src.model,seed=src.seed)
        result.to_csv(path.with_suffix('.tmp'),index=False)
        path.with_suffix('.tmp').replace(path)
        print(path.name,flush=True)


if __name__ == "__main__":
    main()
