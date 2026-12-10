"""Factor the row-8 clean-to-40 dB change through rank and within-type z features."""
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from run_paper_noise import REPORTS, SPLITS, add_measurement_noise, gaussian_noise, load_test_dataset, noise_rms
from eval.rescore import load_trained_model
from models.proposed import contrast_gnn as contrast


@torch.inference_mode()
def main():
    root = REPORTS / "peer_noise_transfer"
    dest = root / "feature_intervention"
    dest.mkdir(exist_ok=True)
    cohort = json.loads((REPORTS / "paper_noise/results/cohort_row8.json").read_text())
    data, _ = load_test_dataset(REPORTS.parent, SPLITS[8])
    cache = data.feeder_cache(cohort["feeder"], cohort["fault"])
    ids = np.asarray(cohort["indices"])
    sample = np.sort(np.random.default_rng(619).choice(ids, 256, replace=False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    sigma = noise_rms(cache, ids, device) * .01
    edges = cache.edge_index.to(device)
    base = contrast.N_BASE
    n = contrast.N_CONTRAST
    for seed in (42, 123, 456):
        path = dest / f"row8_{seed}.csv"
        if path.exists():
            continue
        model = load_trained_model(root / "training/20261129T155544Z", "peer_linear_row8",
                                   seed, root / "configs").scorer.to(device).eval()
        frames = []
        for chunk in np.array_split(sample, 12):
            clean = torch.as_tensor(cache.batch.features[chunk], device=device)
            kinds = clean[0,:,8].long().clamp(0, model.n_types-1)
            z = np.concatenate([gaussian_noise((1,cache.batch.n_nodes,8),seed=2026,
                                feeder_index=int(cache.batch.feeder_index[0]),start=int(i)) for i in chunk])
            noisy = add_measurement_noise(clean, torch.from_numpy(z).to(device), sigma)
            c, cq, cr = contrast.node_features(clean, kinds, model.n_types)
            v, vq, vr = contrast.node_features(noisy, kinds, model.n_types)
            rank = slice(base,base+n)
            type_z = slice(base+2*n,base+3*n)
            for arm in ("clean","40dB","only_rank","except_rank","only_type_z","except_type_z"):
                raw = noisy if arm in ("40dB","except_rank","except_type_z") else clean
                if arm in ("clean","40dB"):
                    logits = model.encode(raw, edges)
                else:
                    use_other = arm.startswith("except")
                    feat = (v if use_other else c).clone()
                    col = rank if arm.endswith("rank") else type_z
                    feat[...,col] = (c if use_other else v)[...,col]
                    q = vq if use_other else cq
                    r = vr if arm in ("only_rank","except_type_z") else cr
                    with patch.object(contrast, "node_features", return_value=(feat,q,r)):
                        logits = model.encode(raw, edges)
                frames.append(pd.DataFrame(dict(seed=seed, scenario=chunk,
                    target=cache.batch.targets[chunk], predicted=logits.argmax(dim=1).cpu().numpy(), arm=arm)))
        pd.concat(frames).to_csv(path.with_suffix(".tmp"),index=False)
        path.with_suffix(".tmp").replace(path)
        print(path.name,flush=True)


if __name__ == "__main__":
    main()
