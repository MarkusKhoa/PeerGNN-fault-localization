"""Compare complete matched seed triplets to the best external family per metric."""
import argparse
import json

import pandas as pd

from run_paper_noise import METRICS, REPORTS, SPLITS
from score_peer_expert_fusion import FusionSource
from summarize_peer_fixed_policy import CONDITIONS, SEEDS, policy_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-source", action="store_true",
                        help="Read only the fusion runs made with the shared-source checkpoint rule")
    suffix = "_shared_source" if parser.parse_args().shared_source else ""
    study = REPORTS / "peer_noise_transfer"
    dest = study / ("expert_fusion" + suffix)
    clean = pd.read_csv(REPORTS / "current_comparison/all_by_seed.csv").rename(columns={"n_eval": "n_test"})
    noise = pd.read_csv(REPORTS / "paper_noise/results/by_seed.csv", dtype={"condition": str})
    noise = noise[~noise.model.str.startswith("PeerGNN")]
    clean = clean[clean.family != "PeerGNN"]
    rows = []
    for row in SPLITS:
        cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text())
        variants = {}
        for name, directory in (("fusion", "expert_fusion"), ("agreement", "agreement_fusion"),
                                ("agreement_hop", "agreement_fusion_hop")):
            path = study / (directory + suffix)
            files = sorted(path.glob(f"row{row}_*.csv"))
            if files:
                scores = pd.concat([pd.read_csv(f, dtype={"condition": str}) for f in files])
                if suffix:
                    for seed, group in scores.groupby("seed"):
                        source = FusionSource(row, seed, shared_source=True)
                        for role, digest in zip(source.roles, source.weight_digests, strict=True):
                            if not group[role + "_sha256"].eq(digest).all():
                                raise ValueError(f"Wrong {role} weights in {name}, row {row}, seed {seed}")
                variants[name] = scores
        for condition in CONDITIONS:
            n = cohort["n_full"] if condition == "clean_full" else len(cohort["indices"])
            ref = clean if condition == "clean_full" else noise[noise.condition == condition]
            ref = ref[(ref.row == row) & (ref.n_test == n)]
            adjusted, _ = policy_scores(row, condition, n)
            candidates = {"adjusted": adjusted}
            for name, table in variants.items():
                part = table[(table.condition == condition) & (table.n_test == n)]
                if condition != "clean_full" and not part.noise_seed.isin(cohort["noise_seeds"]).all():
                    raise ValueError(f"Noise draw mismatch in {name}, row {row}")
                candidates[name] = part
            for name, candidate in candidates.items():
                if len(candidate) != len(SEEDS) or set(candidate.seed) != SEEDS:
                    continue
                if candidate[list(METRICS)].isna().any().any() or not candidate.row.eq(row).all():
                    raise ValueError(f"Incomplete scores for {name}, row {row}")
                for metric in METRICS:
                    eligible = {model: part.set_index("seed")[metric] for model, part in ref.groupby("model")
                                if len(part) == len(SEEDS) and set(part.seed) == SEEDS and part[metric].notna().all()}
                    lower = metric.endswith("_norm")
                    rivals = pd.DataFrame(eligible)
                    means = rivals.mean()
                    leader = means.idxmin() if lower else means.idxmax()
                    value = candidate[metric].mean()
                    margin = (value - means[leader]) * (-1 if lower else 1)
                    best_by_seed = rivals.min(axis=1) if lower else rivals.max(axis=1)
                    seed_margin = (candidate.set_index("seed")[metric] - best_by_seed) * (-1 if lower else 1)
                    rows.append(dict(row=row, condition=condition, n_test=n, candidate=name, metric=metric,
                                     mean=value, rival=leader, rival_mean=means[leader], margin=margin,
                                     same_seed_wins=int((seed_margin >= 0).sum()), n_rivals=len(eligible)))
    table = pd.DataFrame(rows)
    dest.mkdir(exist_ok=True)
    table.to_csv(dest / "external_comparison.csv", index=False)
    print(table.assign(win=table.margin >= 0).pivot_table(
        index=["row", "candidate"], columns="condition", values="win", aggfunc="sum").to_string())
    total_cells = len(SPLITS) * len(CONDITIONS) * len(METRICS)
    for name in ("adjusted", "fusion", "agreement", "agreement_hop"):
        part = table[table.candidate == name]
        print(f"{name}: {len(part)}/{total_cells} cells scored, {(part.margin > 0).sum()} strict wins")


if __name__ == "__main__":
    main()
