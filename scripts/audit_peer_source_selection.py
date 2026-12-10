"""Replay checkpoint choice using source validation Top-1 before reading target scores."""
import json
from pathlib import Path

import pandas as pd


REPORTS = Path(__file__).resolve().parents[1]/"reports"
STUDY = REPORTS/"peer_noise_transfer"
SEEDS = (42,123,456)
METRICS = ("top1","top3","top5","f1_weighted","bbe_norm","wbe_norm")


def main():
    catalog = pd.read_csv(REPORTS/"current_comparison/all_by_seed.csv")
    rows = []
    for row,run in [(7,"20261129T155544Z"),(8,"20261129T155544Z"),(9,"20261129T160309Z")]:
        for seed in SEEDS:
            clean = catalog[(catalog.row==row)&(catalog.seed==seed)&(catalog.model=="PeerGNN no-depth")]
            if len(clean)!=1:
                raise ValueError("Missing or ambiguous clean checkpoint")
            periodic_run = (REPORTS/"paper_noise/training/20261127T055843Z" if row==9 else
                            REPORTS/"fault_transfer/gaussian-row7-row8/20261127T030038Z")
            paths = {"periodic_clean":REPORTS.parent/clean.iloc[0].source,
                     "periodic_gaussian":periodic_run/f"peergnn_gaussian_row{row}/seed_{seed}/summary.json",
                     "linear_gaussian":STUDY/f"training/{run}/peer_linear_row{row}/seed_{seed}/summary.json"}
            saved = {arm:json.loads(path.read_text()) for arm,path in paths.items()}
            val_keys = ("split","seed","val_split","val_fraction","val_feeders","train_feeders","n_train")
            control = saved["periodic_clean"]
            if any(any(s[k]!=control[k] for k in val_keys)
                   or s["val_metrics"]["n_scenarios"]!=control["val_metrics"]["n_scenarios"]
                   for s in saved.values()):
                raise ValueError(f"Source validation mismatched for row {row}, seed {seed}")
            winner = max(saved,key=lambda arm:saved[arm]["val_metrics"]["top1"])
            for arm,s in saved.items():
                rows.append(dict(row=row,seed=seed,variant=arm,selected=arm==winner,
                    val_top1=s["val_metrics"]["top1"],n_val=s["val_metrics"]["n_scenarios"],
                    n_test=s["metrics"]["n_scenarios"],**{m:s["metrics"][m] for m in METRICS}))
    result = pd.DataFrame(rows)
    result.to_csv(STUDY/"source_selection_clean.csv",index=False)
    chosen = result[result.selected].groupby("row")[list(METRICS)].mean()
    chosen.to_csv(STUDY/"source_selected_clean_means.csv")


if __name__ == "__main__":
    main()
