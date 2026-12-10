"""Fit ensemble weights from source validation events using observable sensor noise."""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp

from run_paper_noise import PEER, REPORTS, SPLITS, Source, checkpoint_sources, load_test_dataset, noise_rms, score
from training.dataset import split_train_val


KNOTS = np.array([0., .01, .032, .1])


def basis(features):
    electrical = features[..., :8].detach().cpu().numpy()
    rows = []
    for event in electrical:
        estimates = []
        for values in event.T:
            overflow = np.maximum(-values, values - 1)
            tail = overflow[overflow > 1e-6]
            if len(tail) >= 8:
                estimates.append(np.median(tail) / (.67449 * max(1e-6, np.sqrt(np.mean(values**2)))))
        level = np.median(estimates) if estimates else 0.
        rows.append([np.interp(level, KNOTS, col) for col in np.eye(len(KNOTS))])
    return np.asarray(rows)


def fit(blocks):
    def objective(params):
        loss, grad = 0., np.zeros_like(params)
        for linear, parent, design, targets in blocks:
            delta = linear - parent
            logits = parent + (design @ params)[:, None] * delta
            norm = logsumexp(logits, axis=1)
            idx = np.arange(len(targets))
            loss += np.mean(norm - logits[idx, targets])
            probs = np.exp(logits - norm[:, None])
            grad += design.T @ ((probs * delta).sum(axis=1) - delta[idx, targets]) / len(idx)
        return loss/len(blocks) + .01*np.sum((params-.5)**2), grad/len(blocks) + .02*(params-.5)
    result = minimize(objective, np.full(len(KNOTS), .5), jac=True, method="L-BFGS-B",
                      bounds=[(0., 1.)] * len(KNOTS))
    if not result.success:
        raise ValueError(result.message)
    return result.x


def source_blocks(dataset, linear, parent, saved, seed, device):
    _, val = split_train_val(dataset, fraction=saved["val_fraction"], seed=seed,
                             forbidden_feeders=tuple(saved["test_feeders"]), mode=saved["val_split"])
    rng = np.random.default_rng(6311 + seed)
    blocks = []
    for key, ids in val.grouped_local_indices().items():
        cache = val.feeder_cache(*key)
        chosen = rng.choice(ids, min(128, len(ids)), replace=False)
        edges = cache.edge_index.to(device)
        rms = torch.tensor(saved["selected"]["noise_rms"][key[0]], device=device)
        samples = []
        for offset in range(0, len(chosen), 16):
            subset = chosen[offset:offset+16]
            x = torch.as_tensor(cache.batch.features[subset], device=device).clone()
            z = rng.standard_normal(tuple(x[..., :8].shape), dtype=np.float32)
            scale = np.resize([0., .01, .03162278, .1], len(subset))
            rng.shuffle(scale)
            x[..., :8] += torch.from_numpy(z).to(device) * rms * x.new_tensor(scale)[:, None, None]
            samples.append((linear(x, edges), parent(x, edges), basis(x), cache.batch.targets[subset]))
        blocks.append(tuple(np.concatenate(column) for column in zip(*samples)))
    return blocks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--row", required=True, type=int, choices=SPLITS)
    parser.add_argument("--clean-specialist", action="store_true",
                        help="Mix the sensor-corrected linear model with the clean-trained periodic model")
    parser.add_argument("--device", choices=("cpu","cuda"))
    args = parser.parse_args()
    row = args.row
    train_row = 4 if row in (2, 6) else row
    study = REPORTS / "peer_noise_transfer"
    out = study / ("clean_specialist_ensemble" if args.clean_specialist else "calibrated_ensemble")
    out.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train, _ = load_test_dataset(REPORTS.parent, SPLITS[train_row], role="train")
    test, _ = load_test_dataset(REPORTS.parent, SPLITS[row])
    cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text())
    cache = test.feeder_cache(cohort["feeder"], cohort["fault"])
    ids = np.asarray(cohort["indices"])
    rms = noise_rms(cache, ids, device)
    for parent in checkpoint_sources(row, REPORTS/"paper_noise/training/20261127T055843Z"):
        if parent.model != ("PeerGNN no-depth" if args.clean_specialist else PEER):
            continue
        seed = parent.seed
        path = out / f"row{row}_{seed}.csv"
        if path.exists():
            continue
        checkpoint = study / f"training/{args.run}/peer_linear_row{train_row}/seed_{seed}/summary.json"
        saved = json.loads(checkpoint.read_text())
        other = json.loads(parent.summary.read_text())
        if any(saved[key] != other[key] for key in ["val_fraction", "val_split", "seed", "train_feeders"]):
            raise ValueError("Source validation splits differ")
        if args.clean_specialist:
            from score_peer_expected_type_z import ExpectedSource
            linear = ExpectedSource(study / "training" / args.run, train_row, seed, sensor_policy=True).load(device)
        else:
            linear = Source("linear", seed, checkpoint, study/"configs").load(device)
        periodic = parent.load(device)
        blocks = source_blocks(train, linear, periodic, saved, seed, device)
        weights = fit(blocks)
        audit = []
        for i, (a, b, design, labels) in enumerate(blocks):
            heldout = fit(blocks[:i] + blocks[i+1:])
            calibrated = b + (design @ heldout)[:, None] * (a-b)
            audit.append(dict(events=len(labels), fixed=float(((a+b).argmax(1)==labels).mean()),
                              fitted=float((calibrated.argmax(1)==labels).mean())))
        path.with_suffix(".json").write_text(json.dumps(dict(weights=weights.tolist(), holdouts=audit), indent=2))

        def encode(x, edges):
            w = (basis(x) @ weights)[:, None]
            return w*linear(x, edges) + (1-w)*periodic(x, edges)

        class Calibrated:
            summary = checkpoint

            def load(self, device):
                return encode

        results = list(score(Calibrated(), cache, ids, device, cohort["noise_seeds"], rms))
        full = next(score(Calibrated(), cache, np.arange(len(cache.batch.targets)), device, [], None))
        results.append(dict(full, condition="clean_full"))
        pd.DataFrame(results).assign(row=row, seed=seed).to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(path, flush=True)


if __name__ == "__main__":
    main()
