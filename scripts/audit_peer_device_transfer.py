"""Test the source-trained device classifier on the same clean cases as archived node predictions."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from peer_device_evidence import describe
from run_paper_noise import REPORTS, SPLITS, load_test_dataset


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--row",type=int,required=True,choices=(4,7,8,9))
    args=parser.parse_args()
    row=args.row
    study=REPORTS/"peer_noise_transfer"
    folder=study/"device_evidence"
    model=joblib.load(folder/f"row{row}.joblib")
    dataset,_=load_test_dataset(REPORTS.parent,SPLITS[row])
    cohort=json.loads((REPORTS/f"paper_noise/results/cohort_row{row}.json").read_text())
    key=cohort["feeder"],cohort["fault"]
    batch=dataset.feeder_cache(*key).batch
    ids=dataset.grouped_local_indices()[key]
    kinds=np.unique(batch.features[ids[0],:,8].astype(int))
    frames=[]
    with threadpool_limits(limits=1):
        for start in range(0,len(ids),32):
            chunk=ids[start:start+32]
            stats=np.stack([describe(batch.features[i])[1] for i in chunk])
            probs=model.predict_proba(stats.reshape(-1,stats.shape[-1]))[:,1].reshape(stats.shape[:2])
            frames.append(pd.DataFrame(dict(local_index=chunk,target=batch.targets[chunk],
                device_prediction=kinds[probs.argmax(axis=1)])))
    predictions=pd.concat(frames)
    pairs=[]
    for seed in (42,123,456):
        path=study/f"training/{args.run}/peer_linear_row{row}/seed_{seed}/tables/per_scenario.csv"
        archived=pd.read_csv(path,usecols=["local_index","target","pred_type","true_type","top1","rank_true"])
        match=predictions.merge(archived,on=["local_index","target"],validate="one_to_one")
        if len(match)!=len(ids) or len(archived)!=len(match):
            raise ValueError("Mismatched full clean evaluation cases")
        pairs.append(match.assign(seed=seed))
    pd.concat(pairs).to_csv(folder/f"clean_row{row}_predictions.csv",index=False)


if __name__=="__main__":
    main()
