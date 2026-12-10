"""Fit measurement-noise scales and deadband widths on the training partition."""

from __future__ import annotations

import numpy as np
import torch

from data.measurement_noise import add_measurement_noise, gaussian_noise
from models.proposed.contrast_gnn import N_CONTRAST, TYPE_CHANNEL, contrast_quantities
from training.dataset import ScenarioGraphDataset

CALIBRATION_SEED = 2029
CALIBRATION_SNR_DB = 40
CALIBRATION_SAMPLE_SIZE = 512

VARIANTS = {
    "contrast_gnn_robust_hard_clean": "Hard rank, clean train",
    "contrast_gnn_robust_hard_aug": "Hard rank, noise train",
    "contrast_gnn_robust_deadband_clean": "Deadband, clean train",
    "contrast_gnn_robust_deadband_aug": "Deadband, noise train",
}


@torch.no_grad()
def fit_robustness_calibration(
    fit_data: ScenarioGraphDataset, *, seed: int, deadband: bool,
) -> dict:
    """Per-feeder RMS from fit only, with equal feeder weight for rank widths."""
    feature_groups = {}
    for (feeder, fault_type), indices in sorted(fit_data.grouped_local_indices().items()):
        batch = fit_data.feeder_cache(feeder, fault_type).batch
        feature_groups.setdefault(feeder, []).append((batch, indices))

    rms_by_feeder = {}
    widths_by_feeder = []
    rng = np.random.default_rng([CALIBRATION_SEED, seed])
    for feeder, groups in feature_groups.items():
        signal_squares = np.zeros(TYPE_CHANNEL, dtype=np.float64)
        n_values = 0
        for batch, indices in groups:
            for start in range(0, len(indices), 64):
                x = batch.features[indices[start:start + 64], :, :TYPE_CHANNEL]
                signal_squares += np.einsum("bni,bni->i", x, x, dtype=np.float64)
                n_values += x.shape[0] * x.shape[1]
        rms = np.sqrt(signal_squares / n_values)
        rms_by_feeder[feeder] = rms.tolist()
        if not deadband:
            continue
        sigma = torch.tensor(rms * 10.0 ** (-CALIBRATION_SNR_DB / 20.0), dtype=torch.float32)
        total_cases = sum(len(indices) for _, indices in groups)
        sample = rng.choice(total_cases, size=min(CALIBRATION_SAMPLE_SIZE, total_cases), replace=False)
        error_squares = np.zeros(N_CONTRAST, dtype=np.float64)
        n_errors = 0
        for batch, indices in groups:
            local = np.sort(indices[sample[(sample >= 0) & (sample < len(indices))]])
            sample = sample - len(indices)
            for start in range(0, len(local), 32):
                cases = local[start:start + 32]
                clean = torch.as_tensor(batch.features[cases], dtype=torch.float32)
                draws = np.stack([
                    gaussian_noise((1, batch.n_nodes, TYPE_CHANNEL), seed=CALIBRATION_SEED,
                                   feeder_index=int(batch.feeder_index[case]), start=int(case))[0]
                    for case in cases
                ])
                noisy = add_measurement_noise(clean, torch.from_numpy(draws), sigma)
                error = (contrast_quantities(noisy) - contrast_quantities(clean)).numpy()
                error_squares += np.einsum("bni,bni->i", error, error, dtype=np.float64)
                n_errors += error.shape[0] * error.shape[1]
        widths_by_feeder.append(np.sqrt(2.0 * error_squares / n_errors))

    result = {"noise_rms": rms_by_feeder}
    if deadband:
        result["rank_deadband"] = np.median(widths_by_feeder, axis=0).tolist()
        result["deadband_calibration"] = {
            "snr_db": CALIBRATION_SNR_DB, "noise_seed": CALIBRATION_SEED,
            "max_scenarios_per_feeder": CALIBRATION_SAMPLE_SIZE,
        }
    return result
