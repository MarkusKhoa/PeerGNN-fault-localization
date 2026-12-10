"""Audit source device support and paired clean transfer from LL and LLL to the same LLG events."""
import json

import numpy as np
import pandas as pd

from run_paper_noise import REPORTS, SPLITS, load_test_dataset
from training.dataset import split_train_val


def main():
    root=REPORTS/"peer_noise_transfer"
    run=root/"training/20261129T155544Z"
    support=[]
    signal_rows=[]
    paired=[]
    tables={}
    for row in (7,8):
        dataset,_=load_test_dataset(REPORTS.parent,SPLITS[row],role="train")
        signatures={}
        for key,ids in dataset.grouped_local_indices().items():
            batch=dataset.feeder_cache(*key).batch
            for index in ids:
                target=int(batch.targets[index])
                x=batch.features[index]
                if x[target,8]!=2:
                    continue
                values=np.stack([x[:,0]-x[:,4],x[:,6]-x[:,2],np.abs(x[:,3]-x[:,7])],axis=1)
                ranks=((values<values[target]).mean(axis=0)+.5*(values==values[target]).mean(axis=0))*100
                signatures[key,index]=(target,*map(float,ranks))
        for seed in (42,123,456):
            path=run/f"peer_linear_row{row}/seed_{seed}"
            saved=json.loads((path/"summary.json").read_text())
            fit,_=split_train_val(dataset,fraction=saved["val_fraction"],seed=seed,
                forbidden_feeders=tuple(saved["test_feeders"]),mode=saved["val_split"])
            if len(fit)!=saved["n_train"]:
                raise ValueError("Source split differs from checkpoint")
            for (feeder,fault),ids in fit.grouped_local_indices().items():
                batch=fit.feeder_cache(feeder,fault).batch
                labels=batch.targets[ids]
                types=batch.features[ids,labels,8].astype(int)
                for index in ids[types==2]:
                    target,rise,sag,angle=signatures[(feeder,fault),index]
                    signal_rows.append(dict(row=row,seed=seed,feeder=feeder,target=target,
                        index=int(index),rise=rise,sag=sag,angle=angle))
                for kind in np.unique(types):
                    subset=labels[types==kind]
                    support.append(dict(row=row,seed=seed,feeder=feeder,source_fault=fault,
                                        device=kind,events=len(subset),locations=len(np.unique(subset))))
            tables[row,seed]=pd.read_csv(path/"tables/per_scenario.csv").set_index(["local_index","target"]).sort_index()
        del dataset, fit
    for seed in (42,123,456):
        ll=tables[7,seed]
        lll=tables[8,seed]
        if not ll.index.equals(lll.index) or not ll.true_type.equals(lll.true_type):
            raise ValueError("Incompatible target events")
        for name,mask in [("all",np.ones(len(ll),dtype=bool)),*((str(k),ll.true_type==k) for k in ll.true_type.unique())]:
            a,b=ll.top1[mask],lll.top1[mask]
            paired.append(dict(seed=seed,device=name,events=len(a),ll_hits=a.sum(),lll_hits=b.sum(),
                ll_only=((a==1)&(b==0)).sum(),lll_only=((a==0)&(b==1)).sum()))
    pd.DataFrame(support).to_csv(root/"fit_fault_device_support.csv",index=False)
    pd.DataFrame(paired).to_csv(root/"target_paired_ll_lll.csv",index=False)
    signals=pd.DataFrame(signal_rows)
    stats=signals.groupby(["row","seed","feeder","target"])[["rise","sag","angle"]].mean()
    common=stats.xs(7).join(stats.xs(8),how="inner",lsuffix="_ll",rsuffix="_lll")
    common.to_csv(root/"source_load_matched_signatures.csv")


if __name__=="__main__":
    main()
