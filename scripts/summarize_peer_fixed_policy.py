"""Audit one fixed input-based policy over the seven distinct benchmark splits."""
import json

import pandas as pd

from summarize_peer_noise_candidates import ROOT, STUDY, METRICS, PARENT


SEEDS = {42,123,456}
CONDITIONS = ("clean_full","40","30","20")


def policy_scores(row,condition,n):
    direct = list((STUDY/"expected_z_policy").glob(f"row{row}_*.csv"))
    if direct:
        table = pd.concat([pd.read_csv(p,dtype={"condition":str}) for p in direct])
        selected = table[table.condition==condition]
        if len(selected)==3 and set(selected.seed)==SEEDS and selected.n_test.eq(n).all():
            return selected,"direct"
    cert = STUDY/f"sensor_routes/row{row}.csv"
    if not cert.exists():
        return pd.DataFrame(),"pending"
    route = pd.read_csv(cert,dtype={"condition":str}).set_index("condition").loc[condition]
    if route.events!=n:
        raise ValueError("Routing certificate uses a different cohort")
    if condition=="clean_full" and route.expected_z==n:
        paths = list((STUDY/"expected_type_z").glob(f"row{row}_*.csv"))
        table = pd.concat([pd.read_csv(p) for p in paths]) if paths else pd.DataFrame()
        if len(table) and (not table.n_test.eq(n).all() or not table.condition.eq(condition).all()):
            raise ValueError("Unexpected clean branch cohort")
        return table,"expected_type_z"
    path = STUDY/f"linear_denoised/row{row}_{condition}_2026.csv"
    if condition!="clean_full" and route.draw==2026 and route.denoised==n and path.exists():
        table = pd.read_csv(path,dtype={"condition":str})
        if not (table.condition.eq(condition)&table.draw.eq(2026)).all():
            raise ValueError("Unexpected noise branch cohort")
        return table,"linear_denoise"
    return pd.DataFrame(),"pending"


def main():
    clean = pd.read_csv(ROOT/"current_comparison/all_by_seed.csv").rename(columns={"n_eval":"n_test"})
    parent = pd.read_csv(ROOT/"peer_path_fit/20261128T043940265096Z/interim/metrics_by_seed.csv")
    parent = parent[(parent.arm=="parent") & (parent.condition=="clean") &
                    parent["case"].str.fullmatch(r"row[2346789]")].copy()
    parent["row"] = parent["case"].str[3:].astype(int)
    missing = parent[~parent.row.isin(clean.loc[clean.model==PARENT,"row"])]
    clean = pd.concat([clean,missing.rename(columns={"n":"n_test"}).assign(model=PARENT)],ignore_index=True)
    noise = pd.read_csv(ROOT/"paper_noise/results/by_seed.csv",dtype={"condition":str})
    records=[]
    for row in (2,3,4,6,7,8,9):
        cohort=json.loads((ROOT/f"paper_noise/results/cohort_row{row}.json").read_text())
        for condition in CONDITIONS:
            n=cohort["n_full"] if condition=="clean_full" else len(cohort["indices"])
            scores,source=policy_scores(row,condition,n)
            base=dict(row=row,condition=condition,n_test=n,source=source,n_seeds=len(scores))
            if len(scores)!=3:
                records.append(dict(base,status="pending"))
                continue
            if set(scores.seed)!=SEEDS or not scores.row.eq(row).all() or scores[list(METRICS)].isna().any().any():
                raise ValueError("Invalid candidate scores")
            references=clean if condition=="clean_full" else noise[noise.condition==condition]
            references=references[(references.row==row)&(references.n_test==n)]
            complete=[]
            for name, group in references.groupby("model"):
                if len(group)==3 and set(group.seed)==SEEDS and group[list(METRICS)].notna().all().all():
                    complete.append(name)
            references=references[references.model.isin(complete)]
            mean=scores[list(METRICS)].mean()
            leader=references.groupby("model")[list(METRICS)].mean()
            if leader.empty:
                raise ValueError("No complete cohort-matched competitors")
            for metric in METRICS:
                lower=metric.endswith("norm")
                name=leader[metric].idxmin() if lower else leader[metric].idxmax()
                ref=leader.at[name,metric]
                margin=(ref-mean[metric]) if lower else (mean[metric]-ref)
                records.append(dict(base,status="scored",metric=metric,policy_mean=mean[metric],leader=name,
                                    reference_mean=ref,margin=margin,n_reference_models=len(complete)))
    path=STUDY/"fixed_policy_benchmark.csv"
    pd.DataFrame(records).to_csv(path.with_suffix(".tmp"),index=False)
    path.with_suffix(".tmp").replace(path)


if __name__=="__main__":
    main()
