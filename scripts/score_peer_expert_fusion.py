"""Score one noise-conditioned PeerGNN configuration on the benchmark cohorts."""
import argparse
from dataclasses import replace
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from run_paper_noise import (REPORTS, ROOT, SPLITS, load_test_dataset,
                            load_trained_model, noise_rms, score)
from models.baselines.factory import build_scorer
from models.proposed.peer_expert_fusion import PeerExpertFusion
from training.experiment import load_experiment


class FusionSource:
    roles = ("linear", "periodic_clean", "periodic_gaussian")

    def __init__(self, row, seed, agreement_gate=False, hop_penalty=False, shared_source=False):
        study = REPORTS / "peer_noise_transfer"
        manifest = pd.read_csv(study / "expert_fusion/checkpoint_manifest.csv")
        common_slg = shared_source and row in (2, 4, 6)
        source_row = 2 if common_slg else row
        records = manifest[(manifest.row == source_row) & (manifest.seed == seed)].set_index("expert")
        if not records.index.is_unique or set(records.index) != set(self.roles):
            raise ValueError(f"Incomplete checkpoint triplet for row {row}, seed {seed}")
        records = records.loc[list(self.roles)]
        self.specs = [(ROOT / r.summary, ROOT / r.configs) for r in records.itertuples()]
        self.summary = self.specs[0][0]
        self.weight_digests = records.weights_sha256.tolist()
        self.shared_clean = None
        if common_slg:
            bundle = json.loads((study / "shared_source_checkpoints/periodic_clean.json").read_text())
            if (set(bundle["source_feeders"]) != {"DISCOp23", "EPRIckt5", "IEEE123", "IEEE34"}
                    or bundle["source_fault"] != "SLG" or bundle["expert"] != "periodic_clean"):
                raise ValueError("Invalid shared SLG expert manifest")
            self.shared_clean = bundle
            self.weight_digests[self.roles.index("periodic_clean")] = bundle["weights"][str(seed)]["sha256"]
        self.seed = seed
        self.agreement_gate = agreement_gate
        self.hop_penalty = hop_penalty
        self.model = None

    def _load_shared_clean(self):
        record = self.shared_clean["weights"][str(self.seed)]
        weights = ROOT / record["path"]
        if hashlib.sha256(weights.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Shared checkpoint changed: {weights}")
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        if (saved["seed"] != self.seed or saved["train"] != self.shared_clean["source_feeders"]
                or saved["fold"] != SPLITS[2]):
            raise ValueError("Shared checkpoint source or seed mismatch")
        spec = replace(load_experiment(ROOT / self.shared_clean["config"]), split=saved["fold"])
        expert = build_scorer(spec, seed=self.seed, overrides=saved["selected"])
        expert.load_state_dict(saved["weights"])
        return expert.eval()

    def load(self, device):
        if self.model is None:
            experts = []
            for role, (summary, configs), expected in zip(self.roles, self.specs, self.weight_digests, strict=True):
                if role == "periodic_clean" and self.shared_clean is not None:
                    experts.append(self._load_shared_clean())
                    continue
                weights = summary.parent / "artifacts/contrast_gnn.pt"
                if hashlib.sha256(weights.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Checkpoint changed: {weights}")
                experts.append(load_trained_model(summary.parents[2], summary.parents[1].name,
                                                  self.seed, configs).scorer)
            self.model = PeerExpertFusion(*experts, agreement_gate=self.agreement_gate,
                                          hop_penalty=self.hop_penalty).to(device)
        return lambda x, edges: self.model.encode(x, edges).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", choices=SPLITS, type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--agreement-gate", action="store_true")
    parser.add_argument("--shared-source", action="store_true",
                        help="Use an identical source-fitted checkpoint triplet for rows 2, 4/5 and 6")
    parser.add_argument("--hop-penalty", action="store_true", help="Subtract posterior expected normalized hop error")
    args = parser.parse_args()
    dest = REPORTS / "peer_noise_transfer" / ("agreement_fusion" if args.agreement_gate else "expert_fusion")
    if args.hop_penalty:
        dest = dest.with_name(dest.name + "_hop")
    if args.shared_source:
        dest = dest.with_name(dest.name + "_shared_source")
    dest.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    for row in args.rows:
        cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text())
        dataset, _ = load_test_dataset(ROOT, SPLITS[row])
        cache = dataset.feeder_cache(cohort["feeder"], cohort["fault"])
        ids = np.array(cohort["indices"])
        rms = noise_rms(cache, ids, device)
        for seed in args.seeds:
            path = dest / f"row{row}_{seed}.csv"
            if path.exists():
                continue
            src = FusionSource(row, seed, args.agreement_gate, args.hop_penalty, args.shared_source)
            full = next(score(src, cache, np.arange(cohort["n_full"]), device, [], None))
            results = [dict(full, condition="clean_full", n_test=cohort["n_full"])]
            for record in score(src, cache, ids, device, cohort["noise_seeds"], rms):
                results.append(dict(record, n_test=len(ids)))
            frame = pd.DataFrame(results).assign(row=row, seed=seed)
            if args.shared_source:
                for role, digest in zip(src.roles, src.weight_digests, strict=True):
                    frame[role + "_sha256"] = digest
            frame.to_csv(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
            print(path.name, flush=True)
            del src


if __name__ == "__main__":
    main()
