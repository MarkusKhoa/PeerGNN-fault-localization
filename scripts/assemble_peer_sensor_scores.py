"""Recover full-clean and noisy policy scores when every event takes one previously scored branch."""
import argparse

import pandas as pd

from summarize_peer_noise_candidates import STUDY, METRICS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row",required=True,type=int)
    row=parser.parse_args().row
    routes=pd.read_csv(STUDY/f"sensor_routes/row{row}.csv").set_index("condition")
    if not routes.index.is_unique:
        raise ValueError("Repeated route condition")
    clean=routes.loc["clean_full"]
    if clean.expected_z!=clean.events or clean.denoised!=0:
        raise ValueError("Mixed clean route requires direct scoring")
    archive={}
    for db in ("20","30","40"):
        route=routes.loc[db]
        if route.denoised!=route.events or route.expected_z!=0 or route.draw!=2026:
            raise ValueError("Mixed or unfamiliar noisy route requires direct scoring")
        scores=pd.read_csv(STUDY/f"linear_denoised/row{row}_{db}_2026.csv")
        if sorted(scores.seed)!=[42,123,456] or not ((scores.draw==2026)&(scores.row==row)&(scores.condition==int(db))).all():
            raise ValueError("Incorrect archived denoising scores")
        archive[db]=scores.set_index("seed")
    rows=[]
    for seed in (42,123,456):
        full=pd.read_csv(STUDY/f"expected_type_z/row{row}_{seed}.csv")
        if len(full)!=1 or (full.iloc[0][["condition","row","seed","n_test"]].tolist()!=["clean_full",row,seed,clean.events]):
            raise ValueError("Incorrect archived clean scores")
        rows.append(dict(row=row,seed=seed,condition="clean_full",n_test=clean.events,
                         branch="expected_type_z",**full.iloc[0][list(METRICS)].to_dict()))
        for db, scores in archive.items():
            rows.append(dict(row=row,seed=seed,condition=db,n_test=routes.loc[db,"events"],
                             branch="linear_denoise",**scores.loc[seed,list(METRICS)].to_dict()))
    dest=STUDY/"expected_z_certified"
    dest.mkdir(exist_ok=True)
    path=dest/f"row{row}.csv"
    table=pd.DataFrame(rows)
    if table[list(METRICS)].isna().any().any():
        raise ValueError("Missing branch metric")
    table.to_csv(path.with_suffix(".tmp"),index=False)
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    main()
