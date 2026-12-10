"""Refit one periodic clean expert per seed for the SLG pool shared by rows 2, 4/5, 6."""
import hashlib
import json

import torch
import yaml

from run_paper_noise import REPORTS, ROOT, SPLITS, load_test_dataset
from data.splits import split_spec_by_name
from select_peer_source_recipe import SEEDS, expert_specs, fit_fold
from training.dataset import split_train_val


DEST = REPORTS / "peer_noise_transfer/shared_source_checkpoints"


def fit():
    pool, config = load_test_dataset(ROOT, SPLITS[2], role="train")
    protocol = yaml.safe_load(config.protocol_path.read_text(encoding="utf8"))
    specs = [split_spec_by_name(protocol, SPLITS[row]) for row in (2, 4, 6)]
    common = specs[0]
    if any(set(s.train_feeders) != pool.feeders() or s.fault_types != ("SLG",) for s in specs):
        raise ValueError("Expected the common four-feeder SLG training pool")
    blocked = {f for s in specs for f in s.test_feeders}
    if blocked & pool.feeders():
        raise ValueError("Target feeder found in the source pool")
    clean = expert_specs(2)[1]
    bundle = dict(source_feeders=sorted(pool.feeders()), source_fault="SLG", expert="periodic_clean",
                  config=clean.source_path.relative_to(ROOT).as_posix(), weights={})
    for seed in SEEDS:
        _, inner_val = split_train_val(pool, fraction=clean.val_fraction, seed=seed, mode=clean.val_split,
                                       val_feeders=clean.val_feeders, forbidden_feeders=tuple(sorted(blocked)))
        path = DEST / f"seed_{seed}" / "periodic_clean.pt"
        # run_one_experiment makes exactly this inner split again for fitting and
        # early stopping. Its final scoring pass is restricted to inner validation.
        print(f"Fitting shared SLG expert, seed {seed}, source validation {len(inner_val)}", flush=True)
        fit_fold(config, clean, common, pool, inner_val, seed, path)
        bundle["weights"][seed] = dict(path=path.relative_to(ROOT).as_posix(),
                                      sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    dest = DEST / "periodic_clean.json"
    staging = dest.with_suffix(".tmp")
    staging.write_text(json.dumps(bundle, indent=2), encoding="utf8")
    staging.replace(dest)


if __name__ == "__main__":
    torch.set_num_threads(2)
    fit()
