#!/usr/bin/env python3
"""Score hand-written rules on every feeder (SLG), pick the rule on the training feeders, score it once on unseen feeders.

No training and no label is used by any rule. The rule list is fixed in ``models/baselines/rules.py`` before any result
is read. Selection is by the mean over training feeders of the per-feeder Top-1 (each feeder counts once). Outputs, under
``reports/rule_baselines/<utc run id>/tables``:

* ``rule_metrics_by_feeder.csv``  every rule on every feeder, all metrics;
* ``frozen_rule_metrics.csv``     the rule chosen on each training set, scored on each unseen feeder;
* ``oracle_rule_by_feeder.csv``   the best rule per feeder chosen after seeing that feeder (an upper bound for rules);
* ``rule_baselines.json``         settings, the chosen rules and the numbers behind them.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.graphs import load_feeder_graph  # noqa: E402
from data.loaders import load_scenario_batch  # noqa: E402
from data.paths import require_data_root  # noqa: E402
from eval.figure_jobs import run_id_now  # noqa: E402
from metrics.localization import DEFAULT_COVERAGE_RADII, score_batch, weighted_f1  # noqa: E402
from models.baselines.rules import (  # noqa: E402
    EXPLORATORY_RULES, RULE_NAMES, FeederContext, all_rule_scores, rank_ready, rule_family,
)
from training.config import load_train_config  # noqa: E402

LOG = logging.getLogger("rule_baselines")

ALL_FEEDERS = ("IEEE37", "DISCOp21", "IEEE123", "IEEE34", "EPRIckt7", "DISCOp23", "IEEElv", "EPRIckt24", "EPRIckt5")
TRAIN_SETS = {
    "row2_train": ("IEEE123", "IEEE34", "EPRIckt5", "DISCOp23"),
    "row3_train": ("IEEE123", "IEEE34", "EPRIckt5", "DISCOp23", "IEEElv"),
}
UNSEEN = ("DISCOp21", "EPRIckt24", "EPRIckt7", "IEEE37")
BASELINE = "random"


class _Acc:
    """Running, scenario-weighted metrics for one rule on one feeder."""

    def __init__(self) -> None:
        self.n = 0
        self.sums = {"top1": 0.0, "top3": 0.0, "top5": 0.0, "bbe_hops": 0.0, "wbe_hops": 0.0}
        self.cov = {r: 0.0 for r in DEFAULT_COVERAGE_RADII}
        self.preds: list[np.ndarray] = []

    def add(self, scores, predictions: np.ndarray) -> None:
        n = scores.n_scenarios
        self.n += n
        for key in self.sums:
            self.sums[key] += n * float(getattr(scores, key))
        for radius in self.cov:
            self.cov[radius] += n * float(scores.coverage_at_r[radius])
        self.preds.append(predictions)

    def result(self, targets: np.ndarray, diameter: int) -> dict[str, float]:
        out = {key: value / self.n for key, value in self.sums.items()}
        out["bbe_norm"] = out["bbe_hops"] / diameter
        out["wbe_norm"] = out["wbe_hops"] / diameter
        out["f1_weighted"] = weighted_f1(targets[: self.n], np.concatenate(self.preds))
        for radius, value in self.cov.items():
            out[f"cov{radius}"] = value / self.n
        out["n_scenarios"] = self.n
        return out


def evaluate_feeder(
    features: np.ndarray,
    targets: np.ndarray,
    hops: np.ndarray,
    diameter: int,
    *,
    rule_names: tuple[str, ...] = RULE_NAMES,
    seed: int = 0,
    limit: int | None = None,
) -> dict[str, dict[str, float]]:
    """Metrics of every rule (and a random baseline) on one feeder, scored with ``metrics.localization.score_batch``."""

    if limit is not None:
        features, targets = features[:limit], targets[:limit]
    n_scenarios, n_nodes = features.shape[0], features.shape[1]
    types = np.rint(features[0, :, 8]).astype(np.int64)
    context = FeederContext.from_hops(hops, types)
    rng = np.random.default_rng(seed)
    chunk = int(min(2000, max(50, 4_000_000 // n_nodes)))
    accs = {name: _Acc() for name in (*rule_names, BASELINE)}
    for start in range(0, n_scenarios, chunk):
        x = np.asarray(features[start : start + chunk], dtype=np.float64)
        y = targets[start : start + chunk]
        scores = all_rule_scores(x, types, context, rule_names)
        scores[BASELINE] = rng.random(size=(x.shape[0], n_nodes))
        for name, values in scores.items():
            ready = rank_ready(values, rng)
            accs[name].add(score_batch(ready, y, hops, diameter), np.argmax(ready, axis=1))
        del scores
    return {name: acc.result(targets, diameter) for name, acc in accs.items()}


def choose_rules(table: pd.DataFrame) -> dict[str, dict]:
    """Rule with the highest mean per-feeder Top-1 on each training set (random excluded). Ties go to the first name."""

    chosen = {}
    for set_name, feeders in TRAIN_SETS.items():
        rows = table[table["feeder"].isin(feeders) & (table["rule"] != BASELINE)]
        mean_top1 = rows.groupby("rule")["top1"].mean().reindex(list(RULE_NAMES))
        best = mean_top1.idxmax()
        chosen[set_name] = {"rule": best, "mean_training_top1": float(mean_top1[best]), "train_feeders": list(feeders),
                            "mean_training_top1_all_rules": {k: float(v) for k, v in mean_top1.items()}}
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feeders", nargs="+", default=list(ALL_FEEDERS), choices=ALL_FEEDERS)
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N scenarios of each feeder (smoke test).")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the random tie-break and of the random baseline.")
    parser.add_argument("--exploratory", action="store_true",
                        help="Score only the exploratory 'smallest signal' rules (added after the fixed list was scored).")
    parser.add_argument("--out", default=None, help="Output folder. Defaults to reports/rule_baselines/<utc run id>.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_train_config(REPO_ROOT / "configs" / "train.yaml", repo_root=REPO_ROOT)
    protocol = yaml.safe_load(config.protocol_path.read_text(encoding="utf-8"))
    data_root = require_data_root(config.workspace_root, protocol["data"]["extracted_candidates"])
    suffix = "_exploratory" if args.exploratory else ""
    out_dir = Path(args.out).resolve() if args.out else REPO_ROOT / "reports" / "rule_baselines" / (run_id_now() + suffix)
    rule_names = EXPLORATORY_RULES if args.exploratory else RULE_NAMES
    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for feeder in args.feeders:
        started = time.time()
        batch = load_scenario_batch(data_root, feeder, "SLG")
        graph = load_feeder_graph(data_root, feeder)
        results = evaluate_feeder(batch.features, batch.targets, graph.hops, graph.diameter, rule_names=rule_names,
                                  seed=args.seed, limit=args.limit)
        n_nodes = int(graph.n_nodes)
        for rule, metrics in results.items():
            rows.append({"feeder": feeder, "rule": rule, "family": rule_family(rule), "n_nodes": n_nodes,
                         "diameter": int(graph.diameter), "chance_top1": 1.0 / n_nodes, **metrics})
        best = max((m["top1"] for name, m in results.items() if name != BASELINE))
        LOG.info("%s: %d scenarios, %d nodes, %.0f s, best rule top1 %.3f", feeder, results[BASELINE]["n_scenarios"],
                 n_nodes, time.time() - started, best)
    table = pd.DataFrame(rows)
    table.to_csv(tables / "rule_metrics_by_feeder.csv", index=False)
    if args.exploratory:
        LOG.info("wrote %s (exploratory rules: no selection step)", tables)
        return 0

    summary: dict = {"seed": args.seed, "limit": args.limit, "rules": list(RULE_NAMES),
                     "train_sets": {k: list(v) for k, v in TRAIN_SETS.items()},
                     "selection": "highest mean over training feeders of the per-feeder Top-1 (random excluded)"}
    if all(f in set(table["feeder"]) for f in {x for s in TRAIN_SETS.values() for x in s}):
        chosen = choose_rules(table)
        summary["chosen"] = chosen
        frozen = []
        for set_name, info in chosen.items():
            for feeder in UNSEEN:
                row = table[(table["feeder"] == feeder) & (table["rule"] == info["rule"])]
                if not row.empty:
                    frozen.append({"train_set": set_name, "chosen_rule": info["rule"], **row.iloc[0].to_dict()})
        pd.DataFrame(frozen).to_csv(tables / "frozen_rule_metrics.csv", index=False)
    real = table[table["rule"] != BASELINE]
    oracle = real.loc[real.groupby("feeder")["top1"].idxmax()].sort_values("feeder")
    oracle.to_csv(tables / "oracle_rule_by_feeder.csv", index=False)
    (tables / "rule_baselines.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    LOG.info("wrote %s", tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
