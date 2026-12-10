"""Per-snapshot empirical Bayes denoising for feeder-scaled electrical measurements."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


def has_estimable_tail(snapshots):
    """Whether any channel has enough out-of-range nodes for snapshot noise estimation."""
    values = snapshots[..., :8]
    outside = np.maximum(-values, values - 1) > 1e-6
    return (outside.sum(axis=-2) >= 12).any(axis=-1)


def denoise_angles_from_peers(snapshot):
    """Shrink angles toward peers selected by the other seven measurements and device type."""
    output = snapshot.copy()
    for kind in np.unique(snapshot[:, 8]):
        ids = np.flatnonzero(snapshot[:, 8] == kind)
        if len(ids) < 16:
            continue
        electrical = snapshot[ids, :8]
        scale = np.maximum(electrical.std(axis=0), 1e-6)
        for channel in (1, 3, 5, 7):
            values = electrical[:, channel]
            tail = np.maximum(-values, values - 1)
            tail = tail[tail > 1e-6]
            if len(tail) < 12:
                continue
            sigma = float(np.median(tail)) / 0.67449
            features = np.delete(electrical / scale, channel, axis=1)
            neighbors = cKDTree(features).query(features, k=13)[1]
            # Exclude self explicitly even when measurements coincide.
            peer_values = np.where(neighbors == np.arange(len(ids))[:, None], np.nan, values[neighbors])
            center = np.nanmedian(peer_values, axis=1)
            spread = 1.4826 * np.nanmedian(np.abs(peer_values - center[:, None]), axis=1)
            weight = np.minimum(0.85, sigma**2 / np.maximum(spread**2, 1e-12))
            output[ids, channel] = values + weight * np.clip(center - values, -2*sigma, 2*sigma)
    return output


def _tail_median(values):
    overflow = np.maximum(-values, values - 1)
    tail = overflow[overflow > 1e-6]
    return np.median(tail) if len(tail) >= 12 else None


def denoise_snapshot(snapshot, *, tail_medians=None):
    """Estimate each measurement from its noisy value and same-device-type marginal."""
    output = snapshot.copy()
    types = snapshot[:, 8]
    groups = [np.flatnonzero(types == kind) for kind in np.unique(types)]
    for channel in range(8):
        values = snapshot[:, channel]
        median = _tail_median(values) if tail_medians is None else tail_medians[channel]
        if median is None:
            continue
        sigma = float(median) / 0.67449
        if sigma < 1e-6:
            continue
        # Tabulate the noisy marginal in units of estimated noise. Its log
        # derivative gives the Gaussian posterior mean correction (Tweedie).
        step = max(sigma / 8, 1 / 16384)
        origin = -5 * sigma
        bins = int(np.ceil((1 + 10 * sigma) / step)) + 1
        index = np.clip(np.rint((values - origin) / step).astype(int), 0, bins - 1)
        for ids in groups:
            if len(ids) < 24:
                continue
            counts = np.bincount(index[ids], minlength=bins).astype(float)
            bandwidth = max(1.0, 0.6 * sigma / step)
            density = gaussian_filter1d(counts, bandwidth, mode="constant")
            slope = gaussian_filter1d(counts, bandwidth, order=1, mode="constant")
            shift = sigma**2 * slope[index[ids]] / (step * np.maximum(density[index[ids]], 1e-12))
            output[ids, channel] = np.clip(values[ids] + np.clip(shift, -3*sigma, 3*sigma), 0, 1)
    return output
