#!/usr/bin/env python3
"""Index every GNN training result under reports/step04_train: PeerGNN (contrast_gnn) and the other GNN models.

Reads existing run folders only (no training). Writes reports/experiment_index/<utc run id>/:
  - per_seed.csv : one row per seed of each experiment, with feature set, batch size, epoch budget and stop reason
  - index.md     : grouped statistics (mean +- sample std over seeds) per model, feature set, split and config

RF (b0_*) is not a GNN and is excluded. Code and config ids keep the name contrast_gnn; PeerGNN is the display name.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from eval.figure_jobs import run_id_now  # noqa: E402

FAMILY = {
    "contrast_gnn": "PeerGNN",
    "b1_ggnn": "GGNN",
    "b4_sage": "GraphSAGE",
    "b3_gat": "GAT",
    "sweep_gnn": "SweepGNN",
    "b2_gcn": "GCN",
    "b5_type_gnn": "TypeGNN",
    "b6_hierarchical_gat": "HierGAT",
    "b7_deep_gcn": "Deep-GCN",
}
FAMILY_ORDER = ("PeerGNN", "GGNN", "GraphSAGE", "GAT", "Deep-GCN", "SweepGNN", "GCN", "TypeGNN", "HierGAT")
ROW_OF_SPLIT = {
    "unseen_feeder": "2",
    "unseen_feeder_ggnn": "3",
    "size_transfer": "4/5",
    "fault_slg_to_llg": "6",
    "fault_ll_to_llg": "7",
    "fault_lll_to_llg": "8",
    "fault_llg_to_lll": "9",
}
METRIC_COLS = ("top1", "top3", "top5", "f1_weighted", "bbe_norm", "wbe_norm")
STEP04 = REPO_ROOT / "reports" / "step04_train"


def load_yaml(stem: str) -> dict:
    """Config for a run stem. Seed-split reruns (e.g. *_seed456, *_seeds123_456) use the base config."""

    base = re.sub(r"_seeds?\d+(_\d+)*$", "", stem)
    for candidate in (stem, base):
        path = REPO_ROOT / "configs" / "experiments" / f"{candidate}.yaml"
        if path.exists():
            return yaml.safe_load(path.read_text(encoding="utf8")) or {}
    return {}


def parse_log(path: Path) -> dict[tuple[str, int], tuple[str, int | None]]:
    """(stem, seed) -> (stop reason, last logged epoch) from one run's train.log."""

    out: dict[tuple[str, int], tuple[str, int | None]] = {}
    if not path.exists():
        return out
    cur, last, stopped = None, None, {}
    for line in path.read_text(encoding="utf8", errors="ignore").splitlines():
        if " start " in line and " stem=" in line:
            cur = line.split(" stem=")[1].split()[0]
            last = None
            continue
        if cur is None:
            continue
        if " epoch=" in line and " val_loss=" in line:
            last = int(line.split(" epoch=")[1].split()[0])
        if "early stop at epoch=" in line:
            stopped[cur] = int(line.split("early stop at epoch=")[1].split()[0])
        match = re.search(r"seed_(\d+) top1=", line)
        if match and " wrote " in line:
            seed = int(match.group(1))
            if (cur, seed) not in out:
                reason = "early stop" if stopped.get(cur) == last and last is not None else "hit cap"
                out[(cur, seed)] = (reason, last)
            stopped.pop(cur, None)
            last = None
    return out


def train_batch(batch_sizes: dict) -> int | None:
    """Largest training batch the run used (the cap or the budget-limited size of the biggest feeder)."""

    values = [int(v) for k, v in (batch_sizes or {}).items() if "|train" in k]
    return max(values) if values else None


def variant_of(stem: str) -> str:
    if "noedge" in stem:
        return "no edges"
    if "shuffle" in stem:
        return "label-shuffled control"
    if "structonly" in stem:
        return "structure-only control"
    if "_long" in stem:
        return "40 epochs (sweep)"
    if "direct" in stem:
        return "direct (sweep)"
    if stem.startswith("smoke_"):
        return "smoke"
    return "base"


def feature_label(family: str, cfg: dict) -> str:
    if family == "PeerGNN":
        return "43 (built into model)"
    return str(cfg.get("feature_set", "raw9"))


def seed_rows() -> list[dict]:
    rows: list[dict] = []
    seen_stems: set[str] = set()
    for summary_path in sorted(STEP04.glob("*/*/seed_*/summary.json")):
        seed_dir = summary_path.parent
        stem_dir = seed_dir.parent
        run_dir = stem_dir.parent
        d = json.loads(summary_path.read_text(encoding="utf8"))
        model = d.get("model_id", "")
        if model not in FAMILY:
            continue
        stem = stem_dir.name
        seen_stems.add(stem)
        family = FAMILY[model]
        cfg = load_yaml(stem)
        log = parse_log(run_dir / "logs" / "train.log")
        seed = int(seed_dir.name.split("_")[1])
        reason, last = log.get((stem, seed), ("unknown", None))
        metrics = d.get("metrics", {})
        grid = cfg.get("grid") or {}
        rows.append({
            "family": family,
            "stem": stem,
            "variant": variant_of(stem),
            "run_id": run_dir.name,
            "seed": seed,
            "purpose": "smoke" if stem.startswith("smoke_") else "experiment",
            "split": d.get("split", cfg.get("split", "")),
            "row": ROW_OF_SPLIT.get(d.get("split", cfg.get("split", "")), "?"),
            "feature": feature_label(family, cfg),
            "batch": train_batch(d.get("batch_sizes")),
            "epochs_cfg": cfg.get("epochs"),
            "patience": cfg.get("patience"),
            "lr": cfg.get("lr"),
            "grid": ";".join(f"{k}={v}" for k, v in sorted(grid.items())),
            "epochs_ran": d.get("epochs"),
            "stop": reason,
            "last_logged_epoch": last,
            "selected": json.dumps(d.get("selected", {})),
            "protocol": d.get("protocol", cfg.get("protocol", "")),
            **{m: metrics.get(m) for m in METRIC_COLS},
        })
    # Run-level experiment entries without seed folders (old single-seed runs such as 20261028T074306Z).
    for run_summary in sorted(STEP04.glob("*/summary.json")):
        d = json.loads(run_summary.read_text(encoding="utf8"))
        for stem, exp in (d.get("experiments") or {}).items():
            model = exp.get("model_id") or ("b1_ggnn" if stem.startswith("b1_") else "")
            if model not in FAMILY or stem in seen_stems:
                continue
            family = FAMILY[model]
            cfg = load_yaml(stem)
            m = exp.get("metrics_mean_std", exp.get("metrics", {}))
            for seed in exp.get("seeds", [None]):  # single-seed runs carry no seeds list
                rows.append({
                    "family": family,
                    "stem": stem,
                    "variant": variant_of(stem),
                    "run_id": run_summary.parent.name,
                    "seed": seed,
                    "purpose": "experiment",
                    "split": exp.get("split", cfg.get("split", "")),
                    "row": ROW_OF_SPLIT.get(exp.get("split", ""), "?"),
                    "feature": feature_label(family, cfg),
                    "batch": d.get("batch_size_scenarios"),
                    "epochs_cfg": cfg.get("epochs"),
                    "patience": cfg.get("patience"),
                    "lr": cfg.get("lr"),
                    "grid": "",
                    "epochs_ran": None,
                    "stop": "unknown (run-level summary only)",
                    "last_logged_epoch": None,
                    "selected": "",
                    "protocol": exp.get("protocol", ""),
                    **{k: (m[k]["mean"] if isinstance(m.get(k), dict) else m.get(k)) for k in METRIC_COLS},
                })
    return rows


def group_stats(seeds: pd.DataFrame) -> pd.DataFrame:
    keys = ["family", "variant", "row", "split", "feature", "batch", "epochs_cfg", "patience", "lr", "grid", "purpose"]
    out = []
    for key, sub in seeds.groupby(keys, dropna=False):
        rec = dict(zip(keys, key))
        rec["stems"] = ", ".join(sorted(set(sub["stem"])))
        rec["runs"] = ", ".join(sorted(set(sub["run_id"])))
        rec["n_seeds"] = int(len(sub))
        for col in METRIC_COLS:
            vals = sub[col].dropna()
            rec[f"{col}_mean"] = float(vals.mean()) if len(vals) else None
            rec[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else None
        ran = sub["epochs_ran"].dropna()
        rec["epochs_ran"] = ", ".join(str(int(x)) for x in ran)
        rec["cap_hits"] = int((sub["stop"] == "hit cap").sum())
        rec["unknown_stop"] = int((sub["stop"] == "unknown").sum() + (sub["stop"] == "unknown (run-level summary only)").sum())
        out.append(rec)
    table = pd.DataFrame(out)
    table["family_rank"] = table["family"].map({f: i for i, f in enumerate(FAMILY_ORDER)})
    return table.sort_values(["family_rank", "purpose", "row", "variant", "batch", "epochs_cfg"]).drop(columns="family_rank")


def fmt(mean, std) -> str:
    if mean is None or pd.isna(mean):
        return "n/a"
    if std is None or pd.isna(std):
        return f"{mean:.3f}"
    return f"{mean:.3f} +- {std:.3f}"


def write_markdown(table: pd.DataFrame, seeds: pd.DataFrame, out_path: Path, unrun: list[str]) -> None:
    lines = [
        "# Experiment index: PeerGNN and the other GNN models",
        "",
        "Top-1 accuracy, mean +- sample std over seeds. Smoke runs are listed but are not results.",
        "PeerGNN = `contrast_gnn` in code and configs (display name only). RF is excluded (not a GNN).",
        "`Epochs ran` lists each seed's epoch count; `cap hits` counts seeds that reached the epoch limit without early stopping.",
        "",
    ]
    for family in FAMILY_ORDER:
        sub = table[(table["family"] == family)]
        if sub.empty:
            continue
        lines += [f"## {family}", "",
                  "| Purpose | Variant | Row | Split | Feature | Batch | Epoch cfg (patience, lr) | Grid | Seeds | Top-1 | Top-3 | Top-5 | F1 (w) | BBE (norm) | WBE (norm) | Epochs ran | Cap hits | Stems |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['purpose']} | {r['variant']} | {r['row']} | {r['split']} | {r['feature']} | {int(r['batch']) if pd.notna(r['batch']) else '-'} | "
                f"{int(r['epochs_cfg']) if pd.notna(r['epochs_cfg']) else '-'} ({int(r['patience']) if pd.notna(r['patience']) else '-'}, {r['lr']}) | {r['grid'] or '-'} | {r['n_seeds']} | "
                + " | ".join(fmt(r[f"{c}_mean"], r[f"{c}_std"]) for c in METRIC_COLS) + " | "
                f"{r['epochs_ran'] or '-'} | {r['cap_hits']} | {r['stems']} |"
            )
        lines.append("")
    lines += ["## Configs with no result yet", ""]
    lines += [f"- `{u}`" for u in unrun] or ["- none"]
    lines.append("")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None, help="Output folder. Defaults to reports/experiment_index/<utc run id>.")
    args = parser.parse_args()
    out_dir = Path(args.out).resolve() if args.out else REPO_ROOT / "reports" / "experiment_index" / run_id_now()
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = pd.DataFrame(seed_rows())
    seeds.to_csv(out_dir / "per_seed.csv", index=False)
    table = group_stats(seeds)
    table.to_csv(out_dir / "grouped.csv", index=False)

    with_result = set(seeds["stem"])
    unrun = sorted(
        p.stem for p in (REPO_ROOT / "configs" / "experiments").glob("*.yaml")
        if p.stem not in with_result and yaml.safe_load(p.read_text(encoding="utf8") or "") and
        (yaml.safe_load(p.read_text(encoding="utf8")) or {}).get("model_id") in FAMILY and
        not p.stem.startswith("smoke_")
    )
    write_markdown(table, seeds, out_dir / "index.md", unrun)
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
