"""Score the public Freitas–Coelho checkpoint on its native held-out feeder."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import linear
from torch.utils.data import ConcatDataset, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.graphs import all_pairs_hops, as_undirected_binary
from data.measurement_noise import gaussian_noise
from metrics.localization import score_batch
from scripts.run_paper_noise import METRICS, NOISE_LEVELS, NOISE_SEEDS


@torch.inference_mode()
def main():
    root = ROOT / "reports/paper_noise"
    source = root / "freitas_sources"
    load_args = dict(weights_only=True, map_location="cpu")
    with torch.serialization.safe_globals([ConcatDataset, TensorDataset]):
        dataset = torch.load(source / "unrelated_dataset.pt", **load_args)
    x, targets, feeders = map(torch.stack, zip(*dataset))
    (feeder,) = feeders.unique().tolist()
    # Column 0 identifies real nodes in the original model's padding mask.
    real = x[0, :, 0] != 0
    if not torch.equal(x[:, :, 0] != 0, real.expand_as(x[:, :, 0])):
        raise ValueError("Inconsistent padding on the Freitas–Coelho test feeder")
    targets = real.cumsum(0)[targets] - 1
    x = x[:, real].float()
    adj = torch.load(source / "adj_matrices.pt", **load_args)[feeder][real][:, real].float()
    state = torch.load(source / "64x60_60E_119B_15S_model_state_dict.pt", **load_args)
    hops = all_pairs_hops(as_undirected_binary(adj.numpy()))
    torch.set_num_threads(4)

    def project(inputs, layer):
        return linear(inputs, state[layer + ".weight"], state[layer + ".bias"])

    # Only the observed fault current and voltage drop carry measurement noise.
    # The other columns encode prospective short-circuit current and protection state.
    observed = x[..., 2:] != 0
    rms = (x[..., 2:].square().sum((0, 1)) / observed.sum((0, 1))).sqrt()
    rows = []
    for level, seed in [(None, None), *((level, seed) for level in NOISE_LEVELS for seed in NOISE_SEEDS)]:
        features = x.clone()
        if seed is not None:
            noise = torch.from_numpy(gaussian_noise((*x.shape[:2], 2), seed=seed, feeder_index=feeder, start=0))
            features[..., 2:] += observed * noise * (rms * 10 ** (-level / 20))
        hidden = project(features, "linear_i").relu()
        for _ in range(60):
            message = torch.cat((adj @ hidden, adj.T @ hidden), dim=-1)
            pair = torch.cat((message, hidden), dim=-1)
            z = project(pair, "gru.linear_z").sigmoid()
            r = project(pair, "gru.linear_r").sigmoid()
            candidate = project(torch.cat((message, r * hidden), dim=-1), "gru.linear").tanh()
            hidden = (1 - z) * hidden + z * candidate
        scores = score_batch(project(hidden, "linear_o").squeeze(-1).numpy(), targets.numpy(), hops, int(hops.max()))
        rows.append({"condition": "clean" if level is None else str(level), "noise_seed": seed,
                     "n_test": len(dataset), **{key: getattr(scores, key) for key in METRICS}})
    pd.DataFrame(rows).to_csv(root / "freitas_row1.csv", index=False)


if __name__ == "__main__":
    main()
