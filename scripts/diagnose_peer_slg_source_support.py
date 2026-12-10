"""Count source examples of the SLG load signatures identified in target row 4/5."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_paper_noise import REPORTS, load_test_dataset
from training.dataset import split_train_val


def main():
    study=REPORTS/"peer_noise_transfer"
    paths={seed:Path(json.loads((study/f"voltage_calibration/row4_{seed}.json").read_text())["checkpoint"])
           for seed in (42,123,456)}
    saved={seed:json.loads(path.read_text()) for seed,path in paths.items()}
    ds,_=load_test_dataset(REPORTS.parent,saved[42]["split"],role="train")
    signals={}
    for key,ids in ds.grouped_local_indices().items():
        batch=ds.feeder_cache(*key).batch
        for i in ids:
            t=batch.targets[i]
            x=batch.features[i]
            if int(x[t,8])!=2:
                continue
            q=np.stack((x[:,0]-x[:,4],x[:,6]-x[:,2]),axis=1)
            ranks=(q<q[t]).mean(axis=0)+.5*(q==q[t]).mean(axis=0)
            signals[key,i]=(int(t),bool(ranks[0]>.99),bool(ranks[1]>.99))
    rows=[]
    for seed,s in saved.items():
        fit,_=split_train_val(ds,fraction=s["val_fraction"],seed=seed,
                              forbidden_feeders=tuple(s["test_feeders"]),mode=s["val_split"])
        if len(fit)!=s["n_train"]:
            raise ValueError("Source cohort mismatch")
        for key,ids in fit.grouped_local_indices().items():
            for i in ids:
                if (key,i) in signals:
                    target,rise,sag=signals[key,i]
                    rows.append(dict(seed=seed,feeder=key[0],target=target,extreme_current=rise,extreme_sag=sag))
    events=pd.DataFrame(rows)
    keys=["seed","feeder","extreme_current","extreme_sag"]
    counts=events.groupby(keys).agg(events=("target","size"),locations=("target","nunique"))
    complete=pd.MultiIndex.from_product([list(saved),sorted(events.feeder.unique()),[False,True],[False,True]],
                                        names=keys)
    counts.reindex(complete,fill_value=0).to_csv(study/"row4_source_load_signatures.csv")


if __name__=="__main__":
    main()
