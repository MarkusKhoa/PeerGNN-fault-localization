"""Test single-snapshot denoising on source feeders with known Gaussian contamination."""
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.rescore import load_test_dataset
from models.proposed.peer_snapshot_denoise import denoise_angles_from_peers, denoise_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle-peers", action="store_true")
    parser.add_argument("--split", default="fault_ll_to_llg")
    args = parser.parse_args()
    dataset, _ = load_test_dataset(ROOT,args.split,role="train")
    rng = np.random.default_rng(421)
    rows = []
    for key, indices in dataset.grouped_local_indices().items():
        batch = dataset.feeder_cache(*key).batch
        indices = rng.choice(indices, min(32,len(indices)),replace=False)
        clean = batch.features[indices]
        rms = np.sqrt(np.mean(clean[:,:,:8]**2, axis=(0,1)))
        for db in (20,30,40):
            for event, snapshot in zip(indices,clean):
                noisy = snapshot.copy()
                noisy[:,:8] += rng.standard_normal(noisy[:,:8].shape) * rms * 10**(-db/20)
                restored = denoise_angles_from_peers(noisy) if args.angle_peers else denoise_snapshot(noisy)
                for channel in range(8):
                    original = snapshot[:,channel]
                    rows.append(dict(feeder=key[0],event=event,db=db,channel=channel, mse_noisy=np.mean((noisy[:,channel]-original)**2),mse_denoised=np.mean((restored[:,channel]-original)**2)))
    frame = pd.DataFrame(rows)
    name = f"angle_peer_reconstruction_{args.split}" if args.angle_peers else "source_reconstruction"
    frame.to_csv(ROOT/f"reports/peer_noise_transfer/{name}.csv", index=False)
    means = frame.groupby("db")[["mse_noisy","mse_denoised"]].mean()
    print(1-means.mse_denoised/means.mse_noisy)


if __name__ == "__main__":
    main()
