"""Evaluate source-calibrated physical logits on the original frozen noise cohort."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from fit_peer_physical_logits import CANDIDATE_FEATURES, FEATURES, VOLTAGE_FEATURES, candidate_evidence, evidence
from run_paper_noise import REPORTS, SPLITS, Source, load_test_dataset, noise_rms, score


class CalibratedSource:
    def __init__(self, source, weights, voltage=False, shortlist=False):
        self.source=source
        self.weights=weights
        self.voltage=voltage
        self.shortlist=shortlist
        self.summary=source.summary

    def load(self,device):
        encode=self.source.load(device)
        weights=torch.as_tensor(self.weights,device=device,dtype=torch.float32)
        def calibrated(x,edges):
            logits=encode(x,edges)
            if self.shortlist:
                features,ids=candidate_evidence(x,logits)
                order=(features @ weights).argsort(dim=1,descending=True,stable=True)
                original=torch.as_tensor(logits,device=device)
                return original.scatter(1,ids.gather(1,order),original.gather(1,ids)).cpu().numpy()
            return (evidence(x,edges,logits,self.voltage) @ weights).cpu().numpy()
        return calibrated


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row",type=int,required=True,choices=SPLITS)
    parser.add_argument("--periodic-voltage",action="store_true")
    parser.add_argument("--shortlist",action="store_true")
    parser.add_argument("--device",choices=("cpu","cuda"))
    args=parser.parse_args()
    row=args.row
    train_row=4 if row in (2,6) else row
    root=REPORTS/"peer_noise_transfer"
    dest=root/("shortlist_calibration" if args.shortlist else ("voltage_calibration" if args.periodic_voltage else "calibration"))
    data=[json.loads((dest/f"row{train_row}_{seed}.json").read_text()) for seed in (42,123,456)]
    improvements=[s['top1']-s['parent'] for entry in data for s in entry['source_holdouts']]
    if np.mean(improvements) <= 0:
        print("Physical correction rejected on source-feeder validation",np.mean(improvements))
        return
    device=torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(2)
    dataset,_=load_test_dataset(REPORTS.parent,SPLITS[row])
    cohort=json.loads((REPORTS/f"paper_noise/results/cohort_row{row}.json").read_text())
    cache=dataset.feeder_cache(cohort['feeder'],cohort['fault'])
    ids=np.array(cohort['indices'])
    rms=noise_rms(cache,ids,device)
    for seed,entry in zip((42,123,456),data):
        assert tuple(entry['features'])==(CANDIDATE_FEATURES if args.shortlist else (VOLTAGE_FEATURES if args.periodic_voltage else FEATURES))
        from pathlib import Path
        src=Source("PeerGNN calibrated",seed,Path(entry['checkpoint']),Path(entry.get("configs",root/"configs")))
        output=dest/f"row{row}_{seed}.csv"
        model=CalibratedSource(src,entry['weights'],args.periodic_voltage,args.shortlist)
        results=list(score(model,cache,ids,device,cohort['noise_seeds'],rms))
        if args.shortlist:
            full=next(score(model,cache,np.asarray(dataset.grouped_local_indices()[cohort['feeder'],cohort['fault']]),device,[],None))
            results.append(dict(full,condition="clean_full"))
        frame=pd.DataFrame(results)
        frame.assign(seed=seed,row=row).to_csv(output.with_suffix('.tmp'),index=False)
        output.with_suffix('.tmp').replace(output)


if __name__=='__main__':
    main()
