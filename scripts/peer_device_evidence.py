"""Estimate the faulted device type from source-feeder electrical signatures."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from run_paper_noise import REPORTS, SPLITS, load_test_dataset


def describe(snapshot):
    kinds = snapshot[:,8].astype(int)
    delta = snapshot[:,:4] - snapshot[:,4:8]
    signals = np.column_stack([delta[:,0], -delta[:,2], delta[:,1], delta[:,3],
                               np.abs(delta[:,0]), np.abs(delta[:,1]), np.abs(delta[:,3])])
    scaled = signals / np.maximum(np.abs(signals).max(axis=0),1e-8)
    groups = np.unique(kinds)
    features = []
    for kind in groups:
        values = scaled[kinds==kind]
        features.append(np.concatenate([[kind, len(values)/len(kinds)], values.mean(0),
                                        values.min(0), values.max(0), values.std(0)]))
    return groups,np.stack(features)


def make_source_rows(cache, ids, rng):
    # Source samples determine the scale of the training perturbations.
    rms = np.sqrt(np.mean([np.mean(cache.batch.features[i,:,:8]**2,axis=0) for i in ids],axis=0))
    features, labels, events = [], [], []
    for j,i in enumerate(ids):
        x = cache.batch.features[i].copy()
        scale = (0.,.01,.03162278,.1)[j%4]
        if scale:
            x[:,:8] += rng.standard_normal(x[:,:8].shape,dtype=np.float32)*rms*scale
        groups, stats = describe(x)
        features.append(stats)
        labels.extend(groups==int(x[cache.batch.targets[i],8]))
        events.extend([j]*len(groups))
    return np.concatenate(features),np.asarray(labels),np.asarray(events)


def classifier():
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=18,
                                          l2_regularization=1.,early_stopping=False,random_state=603)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row",type=int,required=True,choices=(4,7,8,9))
    row=parser.parse_args().row
    ds,_=load_test_dataset(REPORTS.parent,SPLITS[row],role="train")
    rng=np.random.default_rng(603)
    source={}
    for key,ids in ds.grouped_local_indices().items():
        idx=rng.choice(ids,min(len(ids),512),replace=False)
        source[key[0]]=make_source_rows(ds.feeder_cache(*key),idx,rng)
    out=REPORTS/"peer_noise_transfer/device_evidence"
    out.mkdir(exist_ok=True)
    audit=[]
    with threadpool_limits(limits=1):
        for heldout in [*source,None]:
            training=[v for k,v in source.items() if k!=heldout]
            x=np.concatenate([v[0] for v in training])
            y=np.concatenate([v[1] for v in training])
            clf=classifier().fit(x,y)
            if heldout is None:
                joblib.dump(clf,out/f"row{row}.joblib")
                break
            test,labels,events=source[heldout]
            scores=clf.decision_function(test)
            prior=pd.Series(x[y,0]).value_counts(normalize=True)
            prior_scores=np.asarray([prior.get(kind,0.) for kind in test[:,0]])
            for event in np.unique(events):
                mask=events==event
                true_kind=int(test[mask][labels[mask]][0,0])
                audit.append(dict(feeder=heldout,event=int(event),true_type=true_kind,
                    predicted=int(test[mask][scores[mask].argmax(),0]),
                    prior=int(test[mask][prior_scores[mask].argmax(),0])))
    results=pd.DataFrame(audit)
    results.to_csv(out/f"source_row{row}.csv",index=False)
    print(json.dumps(dict(row=row,n=len(results),accuracy=float((results.predicted==results.true_type).mean()),
                          prior=float((results.prior==results.true_type).mean()))),flush=True)


if __name__=="__main__":
    main()
