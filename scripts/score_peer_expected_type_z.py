"""Marginalize the clean within-type normalization at the training midpoint of 40 dB."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_paper_noise import REPORTS, SPLITS, load_test_dataset, load_trained_model, noise_rms, score
from models.proposed.peer_noise_inference import PeerNoiseInference


class ExpectedSource:
    def __init__(self, run, row, seed, sensor_policy=False, wide=False):
        self.run, self.row, self.seed = run, row, seed
        self.sensor_policy = sensor_policy
        self.stem = f"peer_linear{'_wide' if wide else ''}_row{row}"
        self.summary = run/self.stem/f"seed_{seed}/summary.json"

    def load(self, device):
        model = load_trained_model(self.run,self.stem,self.seed,
                                   REPORTS/"peer_noise_transfer/configs").scorer.to(device).eval()
        localizer = PeerNoiseInference(model)
        predict = localizer.encode if self.sensor_policy else localizer.encode_clean
        return lambda x, edges: predict(x, edges).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--row",required=True,type=int,choices=SPLITS)
    parser.add_argument("--train-row",type=int,choices=SPLITS,
                        help="Use the checkpoint trained for this row instead of the original transfer checkpoint")
    parser.add_argument("--sensor-policy",action="store_true")
    parser.add_argument("--wide",action="store_true",help="Score the wider Gaussian training range")
    parser.add_argument("--device",choices=("cpu","cuda"))
    args = parser.parse_args()
    row = args.row
    train_row = args.train_row if args.train_row is not None else (4 if row in (2,6) else row)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(2)
    ds,_ = load_test_dataset(REPORTS.parent,SPLITS[row])
    cohort = json.loads((REPORTS/f"paper_noise/results/cohort_row{row}.json").read_text())
    cache = ds.feeder_cache(cohort["feeder"],cohort["fault"])
    ids = ds.grouped_local_indices()[cohort["feeder"],cohort["fault"]]
    output_name = "expected_z_policy" if args.sensor_policy else "expected_type_z"
    out = REPORTS/"peer_noise_transfer"/(output_name + ("_wide" if args.wide else ""))
    out.mkdir(exist_ok=True)
    for seed in (42,123,456):
        path = out/f"row{row}_{seed}.csv"
        if path.exists():
            continue
        src = ExpectedSource(args.run,train_row,seed,args.sensor_policy,args.wide)
        result = next(score(src,cache,ids,device,[],None))
        rows = [dict(result,condition="clean_full",n_test=len(ids))]
        if args.sensor_policy:
            subset = np.asarray(cohort["indices"])
            rows.extend(dict(s,n_test=len(subset)) for s in score(src,cache,subset,device,cohort["noise_seeds"],
                                                                  noise_rms(cache,subset,device)))
        pd.DataFrame(rows).assign(row=row,seed=seed,checkpoint=str(src.summary)).to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(path.name,flush=True)


if __name__ == "__main__":
    main()
