"""Check input-based routing on the exact snapshots used in the saved branch evaluations."""
import argparse
import json

import numpy as np
import pandas as pd

from run_paper_noise import REPORTS, SPLITS, gaussian_noise, load_test_dataset, noise_rms
from models.proposed.peer_snapshot_denoise import has_estimable_tail


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row",type=int,required=True,choices=SPLITS)
    parser.add_argument("--confirm",action="store_true")
    args=parser.parse_args()
    row=args.row
    cohort=json.loads((REPORTS/f"paper_noise/results/cohort_row{row}.json").read_text())
    ds,_=load_test_dataset(REPORTS.parent,SPLITS[row])
    key=cohort["feeder"],cohort["fault"]
    cache=ds.feeder_cache(*key)
    ids=np.asarray(cohort["indices"])
    full_ids=ds.grouped_local_indices()[key]
    rms=noise_rms(cache,ids,"cpu").numpy()
    results=[]
    for condition, subset in (("clean_full",full_ids),("clean",ids)):
        count=sum(int(has_estimable_tail(cache.batch.features[chunk]).sum()) for chunk in np.array_split(subset,64))
        results.append(dict(row=row,condition=condition,draw=0,events=len(subset),denoised=count,expected_z=len(subset)-count))
    for draw in ([2027,2028] if args.confirm else cohort["noise_seeds"]):
        counts={db:0 for db in cohort["snr_db"]}
        for i in ids:
            raw=cache.batch.features[i]
            z=gaussian_noise((1,cache.batch.n_nodes,8),seed=draw,feeder_index=int(cache.batch.feeder_index[0]),start=int(i))[0]
            for db in counts:
                # Keep the float32 operations identical to score_peer_snapshot_denoise.
                noisy=raw.copy()
                noisy[:,:8]+=z*(rms*10**(-db/20))
                counts[db]+=int(has_estimable_tail(noisy))
        for db,count in counts.items():
            results.append(dict(row=row,condition=str(db),draw=draw,events=len(ids),denoised=count,expected_z=len(ids)-count))
    out=REPORTS/"peer_noise_transfer/sensor_routes"
    out.mkdir(exist_ok=True)
    suffix="_fresh" if args.confirm else ""
    pd.DataFrame(results).to_csv(out/f"row{row}{suffix}.csv",index=False)
    print(results,flush=True)


if __name__=="__main__":
    main()
