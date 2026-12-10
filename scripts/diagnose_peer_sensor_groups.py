"""Paired diagnostic at 20 dB, restoring one sensor family to its clean value."""
import json

import numpy as np
import pandas as pd
import torch

from run_paper_noise import (PEER, REPORTS, SPLITS, Source, add_measurement_noise,
                             checkpoint_sources, gaussian_noise, load_test_dataset, noise_rms)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    study = REPORTS / "peer_noise_transfer"
    out = study / "sensor_restoration"
    out.mkdir(exist_ok=True)
    groups = {"noisy": [], "current_magnitudes": [0, 4], "voltage_magnitudes": [2, 6],
              "angles": [1, 3, 5, 7], "clean": list(range(8))}
    for row in (8, 7, 4):
        cohort = json.loads((REPORTS / f"paper_noise/results/cohort_row{row}.json").read_text())
        ds, _ = load_test_dataset(REPORTS.parent, SPLITS[row])
        cache = ds.feeder_cache(cohort["feeder"], cohort["fault"])
        batch = cache.batch
        ids = np.asarray(cohort["indices"])
        rms = noise_rms(cache, ids, device)
        subset = np.sort(np.random.default_rng(619).choice(ids, 256, replace=False))
        sources = [s for s in checkpoint_sources(row, REPORTS / "paper_noise/training/20261127T055843Z")
                   if s.model == PEER]
        for seed in (42, 123, 456):
            checkpoint = study / f"training/20261129T155544Z/peer_linear_row{row}/seed_{seed}/summary.json"
            if checkpoint.exists():
                sources.append(Source("PeerGNN linear", seed, checkpoint, study / "configs"))
        for source in sources:
            path = out / f"row{row}_{source.model}_{source.seed}.csv"
            if path.exists():
                continue
            encode = source.load(device)
            edges = cache.edge_index.to(device)
            records = []
            for chunk in np.array_split(subset, 8):
                clean = torch.as_tensor(batch.features[chunk], device=device)
                z = np.concatenate([gaussian_noise((1, batch.n_nodes, 8), seed=2026,
                                    feeder_index=int(batch.feeder_index[0]), start=int(i)) for i in chunk])
                noisy = add_measurement_noise(clean, torch.from_numpy(z).to(device), rms * 0.1)
                for group, channels in groups.items():
                    restored = noisy.clone()
                    restored[:, :, channels] = clean[:, :, channels]
                    pred = encode(restored, edges).argmax(axis=1)
                    records.append(pd.DataFrame(dict(scenario=chunk, target=batch.targets[chunk],
                                                     predicted=pred, restored=group, row=row, seed=source.seed,
                                                     model=source.model)))
            pd.concat(records).to_csv(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
            print(path.name, flush=True)


if __name__ == "__main__":
    main()
