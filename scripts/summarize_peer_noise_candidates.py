"""Summarize complete three-seed comparisons against the archived benchmark."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'reports'
STUDY = ROOT / 'peer_noise_transfer'
METRICS = ('top1','top3','top5','f1_weighted','bbe_norm','wbe_norm')
PARENT = 'PeerGNN no-depth + Gaussian'


def main():
    archive = pd.read_csv(ROOT / 'paper_noise/results/by_seed.csv')
    tables = []
    for path in sorted((STUDY/'training').glob('*/noise*/*.csv')):
        frame = pd.read_csv(path)
        frame['variant'] = path.parent.name.removeprefix('noise_').replace('noise','wide')
        tables.append(frame)
    for path in sorted((STUDY/'denoised').glob('*.csv')):
        tables.append(pd.read_csv(path).assign(variant='snapshot_denoise'))
    for path in sorted((STUDY/'linear_denoised').glob('*.csv')):
        tables.append(pd.read_csv(path).assign(variant='linear_denoise'))
    for variant in ('angle_peers', 'linear_angle_peers', 'embedding_ensemble', 'calibrated_ensemble',
                    'denoised_ensemble', 'smoothed_linear', 'voltage_calibration', 'sensor_policy_linear',
                    'expected_type_z', 'device_calibrated_linear', 'expected_z_policy', 'expected_z_certified'):
        for path in sorted((STUDY/variant).glob('*.csv')):
            tables.append(pd.read_csv(path).assign(variant=variant))
    for path in sorted((STUDY/'training').glob('*/transfer_clean/*.csv')):
        tables.append(pd.read_csv(path))
    if not tables:
        return
    experiments = pd.concat(tables,ignore_index=True)
    experiments['condition'] = experiments.condition.astype(str)
    # Treat full clean evaluation as a distinct cohort from the 1,024-event subset.
    full = []
    for path in sorted((STUDY/"training").glob("*/peer_*_row*/seed_*/summary.json")):
        saved = json.loads(path.read_text())
        variant, row = saved["yaml_stem"].removeprefix("peer_").rsplit("_row",1)
        full.append(dict(row=int(row),seed=saved["seed"],variant=variant,condition="clean_full",
                         n_test=saved["metrics"]["n_scenarios"],**{m:saved["metrics"][m] for m in METRICS}))
    experiments = pd.concat([experiments,pd.DataFrame(full)],ignore_index=True)
    full_archive = pd.read_csv(ROOT/"current_comparison/all_by_seed.csv")
    full_archive = full_archive[(~full_archive.family.isin(["PeerGNN","PeerRerank"])) | (full_archive.model==PARENT)]
    full_archive = full_archive.rename(columns={"n_eval":"n_test"}).assign(condition="clean_full")
    for row in experiments.loc[experiments.condition == "clean_full", "row"].unique():
        parent_scores = full_archive[(full_archive.row==row)&(full_archive.model==PARENT)]
        if parent_scores.empty:
            # Rows 2/4/6 reuse the four-feeder augmented checkpoint.
            row_sources = pd.read_csv(ROOT/"peer_path_fit/20261128T043940265096Z/interim/metrics_by_seed.csv")
            parent = row_sources[(row_sources["case"]==f"row{row}")&(row_sources.condition=="clean")&(row_sources.arm=="parent")]
            if len(parent)==3:
                full_archive = pd.concat([full_archive,parent.assign(condition="clean_full",row=row,model=PARENT)])
    archive = pd.concat([archive,full_archive],ignore_index=True)
    records = []
    for (row, condition, variant), group in experiments.groupby(['row','condition','variant']):
        group = group.groupby('seed')[list(METRICS)].mean()
        refs = archive[(archive.row == row) & (archive.condition == condition)]
        baseline = refs[~refs.model.str.startswith(('PeerGNN','PeerRerank'))]
        for metric in METRICS:
            lower = metric.endswith('norm')
            means = baseline.groupby('model')[metric].mean()
            leader = means.idxmin() if lower else means.idxmax()
            paired = refs[refs.model==leader].set_index('seed').loc[group.index,metric]
            parent = refs[refs.model==PARENT].set_index('seed')[metric].reindex(group.index)
            factor = -1 if lower else 1
            records.append(dict(row=row,condition=condition,variant=variant,metric=metric,n_seeds=len(group),
                                seeds=','.join(map(str,group.index)),mean=group[metric].mean(),baseline=leader,
                                baseline_mean=paired.mean(),parent_mean=parent.mean(),gain_vs_baseline=factor*(group[metric]-paired).mean(),
                                gain_vs_parent=factor*(group[metric]-parent).mean(),seeds_beating_baseline=int((factor*(group[metric]-paired)>1e-12).sum())))
    summary = pd.DataFrame(records)
    summary.to_csv(STUDY/'candidate_comparison.csv',index=False)
    matched = summary[(summary.n_seeds == 3) & summary.condition.isin(["clean","40","30","20"])]
    grouping = ["variant","row","condition"]
    wins = matched.assign(win=matched.gain_vs_baseline > 1e-12).groupby(grouping).win.sum()
    top1 = matched[matched.metric == "top1"].set_index(grouping)
    table = top1[["mean","baseline","baseline_mean","parent_mean"]].join(wins.rename("metrics_won"))
    table = table.rename(columns={"mean":"candidate_top1","baseline_mean":"baseline_top1","parent_mean":"parent_top1"})
    table.to_csv(STUDY/"three_seed_cohort_scores.csv")


if __name__ == '__main__':
    main()
