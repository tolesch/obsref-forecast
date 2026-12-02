"""Forecast error and the surgery-clustered bootstrap (Sec. IV-C)."""

from __future__ import annotations

import numpy as np

from .forecast import last_observation


def point_errors(prediction, real, valid, fit_end):
    """Mean error over valid frames after fit_end, at points seen in the prefix.

    Returns the mean, the per-frame mean and the per-frame counts.
    """
    _, ids = last_observation(real, valid, fit_end)
    mask = valid & (ids >= 0)[None]
    mask[: fit_end + 1] = False
    error = np.linalg.norm(prediction - real, axis=-1)
    if not mask.any() or not np.isfinite(error[mask]).all():
        raise ValueError('No finite valid held-out error')

    sums = np.where(mask, error, 0).sum(1)
    counts = mask.sum(1)
    per_frame = np.divide(sums, counts, out=np.full(len(real), np.nan), where=counts > 0)
    return float(error[mask].mean()), per_frame, counts


def cluster_bootstrap(rows, numerator, denominator, count=10000, seed=8021):
    """Median within-clip ratio with a 95% interval from resampling surgeries."""
    clusters = sorted({r['surgery'] for r in rows})
    ratios = np.asarray([r[numerator] / r[denominator] for r in rows])
    summary = dict(median_ratio=float(np.median(ratios)), wins=int((ratios < 1).sum()), n=len(rows))
    if len(clusters) < 2:
        return dict(summary, ci95=None, n_surgeries=len(clusters))

    by_cluster = {
        c: np.asarray([r[numerator] / r[denominator] for r in rows if r['surgery'] == c])
        for c in clusters
    }
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(count):
        drawn = rng.choice(clusters, len(clusters), replace=True)
        estimates.append(np.median(np.concatenate([by_cluster[c] for c in drawn])))
    ci95 = np.percentile(estimates, [2.5, 97.5]).tolist()
    return dict(summary, ci95=ci95, n_surgeries=len(clusters))
