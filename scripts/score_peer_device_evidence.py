"""Fuse source-estimated device-type probabilities with a fixed PeerGNN localization head."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from peer_device_evidence import describe
from run_paper_noise import REPORTS, SPLITS, Source, load_test_dataset, noise_rms, score
from models.proposed.peer_snapshot_denoise import denoise_snapshot


class DeviceSource:
    def __init__(self,source,classifier):
        self.source=source
        self.classifier=classifier
        self.summary=source.summary

    def load(self,device):
        backbone=self.source.load(device)
        def encode(x,edges):
            snapshots=np.stack([denoise_snapshot(v) for v in x.cpu().numpy()])
            logits=backbone(torch.from_numpy(snapshots).to(device),edges).astype(np.float64)
            labels=snapshots[0,:,8].astype(int)
            groups=np.unique(labels)
            stats=np.stack([describe(v)[1] for v in snapshots])
            with threadpool_limits(limits=2):
                probs=self.classifier.predict_proba(stats.reshape(-1,stats.shape[-1]))[:,1].reshape(stats.shape[:2])
            aux=np.log(np.maximum(probs,1e-12))
            aux-=logsumexp(aux,axis=1,keepdims=True)
            mass=np.stack([logsumexp(logits[:,labels==t],axis=1) for t in groups],axis=1)
            mass-=logsumexp(mass,axis=1,keepdims=True)
            fused=np.logaddexp(mass,aux)-np.log(2.)
            return logits+(fused-mass)[:,np.searchsorted(groups,labels)]
        return encode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--row",type=int,required=True,choices=(4,7,8,9))
    args=parser.parse_args()
    row=args.row
    study=REPORTS/"peer_noise_transfer"
    audit=pd.read_csv(study/f"device_evidence/source_row{row}.csv")
    hit=(audit.true_type==audit.predicted).groupby(audit.feeder).mean()
    prior=(audit.true_type==audit.prior).groupby(audit.feeder).mean()
    if (hit-prior).mean()<=0:
        print("Source device predictor did not improve on the feeder-prior control",flush=True)
        return
    clf=joblib.load(study/f"device_evidence/row{row}.joblib")
    out=study/"device_calibrated_linear"
    out.mkdir(exist_ok=True)
    ds,_=load_test_dataset(REPORTS.parent,SPLITS[row])
    cohort=json.loads((REPORTS/f"paper_noise/results/cohort_row{row}.json").read_text())
    cache=ds.feeder_cache(cohort["feeder"],cohort["fault"])
    ids=np.asarray(cohort["indices"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    rms=noise_rms(cache,ids,device)
    for seed in (42,123,456):
        path=out/f"row{row}_{seed}.csv"
        if path.exists():
            continue
        checkpoint=args.run/f"peer_linear_row{row}/seed_{seed}/summary.json"
        model=DeviceSource(Source("linear",seed,checkpoint,study/"configs"),clf)
        full=next(score(model,cache,np.arange(len(cache.batch.targets)),device,[],None))
        results=[dict(full,condition="clean_full")]
        results.extend(score(model,cache,ids,device,cohort["noise_seeds"],rms))
        pd.DataFrame(results).assign(row=row,seed=seed).to_csv(path.with_suffix(".tmp"),index=False)
        path.with_suffix(".tmp").replace(path)
        print(path.name,flush=True)


if __name__=="__main__":
    main()
