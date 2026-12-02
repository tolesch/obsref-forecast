"""Observation referencing and the baselines (Sec. III-B4, IV-B).

Every forecast starts from each point's last valid observation before the cutoff.
"""

from __future__ import annotations

import numpy as np

VELOCITY_WINDOWS = [3, 5, 10, 20, 40]
RIDGE_PENALTIES = [0.001, 0.01, 0.1, 1.0, 10.0]


def at_frames(trajectory, ids):
    """trajectory[ids[i], i] for every point i (frame 0 where ids is -1)."""
    return trajectory[np.maximum(ids, 0), np.arange(trajectory.shape[1])]


def last_observation(real, valid, fit_end):
    """Each point's last valid position up to fit_end and its frame (-1 if never seen)."""
    frames = np.arange(fit_end + 1)[:, None]
    ids = np.where(valid[: fit_end + 1], frames, -1).max(0)
    return at_frames(real, ids), ids


def referenced(simulated, real, valid, fit_end):
    """Eq. (5): x_obs(t*) + x_sim(t) - x_sim(t*)."""
    observed, ids = last_observation(real, valid, fit_end)
    return simulated + (observed - at_frames(simulated, ids))[None]


def persistence(real, valid, fit_end):
    observed, _ = last_observation(real, valid, fit_end)
    return np.broadcast_to(observed[None], real.shape)


def constant_velocity(real, valid, fit_end, window, timestamps=None):
    """Least-squares velocity over the last `window` frames, extrapolated from x(t*)."""
    start = max(0, fit_end + 1 - int(window))
    recent = real[start : fit_end + 1]
    mask = valid[start : fit_end + 1].astype(float)
    if timestamps is None:
        all_times = np.arange(len(real), dtype=float)
    else:
        all_times = np.asarray(timestamps)
    times = all_times[start : fit_end + 1, None]

    count = mask.sum(0).clip(1)
    mean_time = (times * mask).sum(0) / count
    mean_position = (recent * mask[..., None]).sum(0) / count[:, None]
    centered = times - mean_time[None]
    denominator = (centered**2 * mask).sum(0)
    numerator = (centered[..., None] * (recent - mean_position[None]) * mask[..., None]).sum(0)
    slope = np.divide(
        numerator,
        denominator[:, None],
        out=np.zeros_like(numerator),
        where=denominator[:, None] > 0,
    )

    observed, ids = last_observation(real, valid, fit_end)
    elapsed = all_times[:, None] - all_times[np.maximum(ids, 0)][None]
    return observed[None] + elapsed[..., None] * slope[None]


def tool_ridge(real, valid, tool, fit_end, ridge):
    """Per-point 3x3 linear map from jaw to tissue displacement, Eq. (10)."""
    mask = valid[: fit_end + 1].astype(float)
    first = valid[: fit_end + 1].argmax(0)
    U = tool[: fit_end + 1, None] - tool[first][None]
    Y = real[: fit_end + 1] - at_frames(real, first)[None]

    UU = np.einsum('tni,tnj,tn->nij', U, U, mask)
    UY = np.einsum('tni,tnj,tn->nij', U, Y, mask)
    scale = (np.trace(UU, axis1=1, axis2=2) / 3).clip(1e-12)
    A = np.linalg.solve(UU + (ridge * scale)[:, None, None] * np.eye(3), UY)

    observed, ids = last_observation(real, valid, fit_end)
    jaw_motion = tool[:, None] - tool[np.maximum(ids, 0)][None]
    return observed[None] + np.einsum('tni,nij->tnj', jaw_motion, A)


def choose(options, predict, real, valid, split):
    from .metrics import point_errors

    scores = {option: point_errors(predict(option), real, valid, split)[0] for option in options}
    return min(scores, key=scores.get), scores


def baselines(data):
    """Persistence, constant velocity and tool ridge.

    Window and penalty are chosen on a 70/30 split of the observed prefix.
    """
    real = data['real'].astype(np.float64)
    valid = data['valid']
    tool = data['tool'].astype(np.float64)
    end = int(data['fit_end'])
    times = data.get('times', np.arange(len(real)) / float(data['fps']))
    split = max(2, int(0.7 * (end + 1)) - 1)

    prefix_real, prefix_valid, prefix_tool = real[: end + 1], valid[: end + 1], tool[: end + 1]
    windows = [w for w in VELOCITY_WINDOWS if w <= split + 1]
    window, window_scores = choose(
        windows,
        lambda w: constant_velocity(prefix_real, prefix_valid, split, w, times[: end + 1]),
        prefix_real,
        prefix_valid,
        split,
    )
    ridge, ridge_scores = choose(
        RIDGE_PENALTIES,
        lambda r: tool_ridge(prefix_real, prefix_valid, prefix_tool, split, r),
        prefix_real,
        prefix_valid,
        split,
    )

    predictions = {
        'persistence': persistence(real, valid, end),
        'velocity': constant_velocity(real, valid, end, window, times),
        'tool_ridge': tool_ridge(real, valid, tool, end, ridge),
    }
    selection = dict(
        velocity=dict(window=window, validation_scores=window_scores),
        tool_ridge=dict(ridge=ridge, validation_scores=ridge_scores),
        validation_fit_end=split,
    )
    return predictions, selection
