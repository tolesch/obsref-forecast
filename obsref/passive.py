"""Passive periodic-motion case study (Sec. IV-E, V-D).

Displacement from a reference shape is projected on 32 graph-Laplacian modes.
The mode coefficients follow a constant, a linear trend and three harmonics of
a frequency found in 0.10-0.67 Hz after cubic detrending.

References
  Vallet, Levy. Spectral Geometry Processing with Manifold Harmonics. Computer Graphics
    Forum 2008 (spatial basis).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import eigsh

from .forecast import last_observation
from .metrics import point_errors
from .residual import knn_laplacian

LOW_HZ, HIGH_HZ = 0.1, 1 / 1.5


def spatial_basis(reference, k=12, modes=32):
    """Laplacian modes with a fixed start vector and sign convention."""
    laplacian = knn_laplacian(reference, k)
    start = np.sin(np.arange(len(reference)) * np.sqrt(2.0) + 0.25)
    values, phi = eigsh(
        laplacian.astype(float), k=modes, sigma=-1e-6, which='LM', v0=start, tol=1e-10
    )
    order = np.argsort(values)
    values, phi = values[order], phi[:, order]
    for col in range(modes):
        if phi[np.argmax(np.abs(phi[:, col])), col] < 0:
            phi[:, col] *= -1
    return phi, values


def valid_mean(real, valid):
    counts = valid.sum(0)
    if (counts == 0).any():
        raise ValueError('Reference contains an unobserved point')
    return np.where(valid[..., None], real, 0.0).sum(0) / counts[:, None]


def modal_coefficients(real, valid, reference, phi):
    """Per-frame least squares over the visible points (NaN when under-determined)."""
    centered = np.where(valid[..., None], real - reference, 0.0)
    rhs = np.einsum('nk,tnd->tkd', phi, centered, optimize=True)
    coefficients = np.full_like(rhs, np.nan)

    factors = {}
    for t, visible in enumerate(valid):
        key = np.packbits(visible).tobytes()
        if key not in factors:
            rows = phi[visible]
            gram = rows.T @ rows
            solvable = len(rows) >= phi.shape[1] and np.linalg.eigvalsh(gram)[0] > 1e-10
            factors[key] = cho_factor(gram, lower=True) if solvable else None
        if factors[key] is not None:
            coefficients[t] = cho_solve(factors[key], rhs[t])
    return coefficients


def fit_case_prefix(real, valid, cutoff, reference_start):
    """Reference shape, basis and coefficients from frames up to the cutoff."""
    real, valid = real[: cutoff + 1], valid[: cutoff + 1]
    window_real, window_valid = real[reference_start:], valid[reference_start:]

    reference = valid_mean(window_real, window_valid)
    phi, eigenvalues = spatial_basis(reference)
    coefficients = modal_coefficients(real, valid, reference, phi)
    observed, ids = last_observation(window_real, window_valid, cutoff - reference_start)
    if (ids < 0).any():
        raise ValueError('Point unobserved in common reference window')
    return reference, phi, eigenvalues, coefficients, observed


def temporal_design(times, model):
    dt = np.asarray(times) - model['cutoff_seconds']
    columns = [np.ones(len(dt)), dt / model['scale_seconds']]
    if model['frequency_hz'] is not None:
        for h in (1, 2, 3):
            phase = 2 * np.pi * h * model['frequency_hz'] * dt
            columns += [np.cos(phase), np.sin(phase)]
    return np.stack(columns, axis=1)


def dominant_frequency(t, y, cutoff, span):
    """Frequency in the band with the most power after removing a cubic trend."""
    u = (t - cutoff) / span
    cubic = np.stack([u**i for i in range(4)], axis=1)
    detrended = y - cubic @ np.linalg.lstsq(cubic, y, rcond=None)[0]

    count = int(np.ceil((HIGH_HZ - LOW_HZ) * 8 * span)) + 1
    frequencies = np.linspace(LOW_HZ, HIGH_HZ, count)
    transform = np.exp(-2j * np.pi * frequencies[:, None] * (t - cutoff)[None])
    power = np.abs(transform @ detrended) ** 2
    best = int(np.argmax(power.sum(1)))
    return float(frequencies[best]), best in (0, len(frequencies) - 1)


def temporal_fit(coefficients, times, cutoff, harmonic=True):
    usable = np.isfinite(coefficients).all(axis=(1, 2))
    t = times[usable]
    y = coefficients[usable].reshape(usable.sum(), -1)
    if len(t) < 16:
        raise ValueError('Too few usable modal frames')
    span = max(float(t[-1] - t[0]), 1e-6)

    frequency, at_edge = None, False
    if harmonic:
        frequency, at_edge = dominant_frequency(t, y, cutoff, span)
    model = dict(
        frequency_hz=frequency,
        at_band_edge=at_edge,
        cutoff_seconds=float(cutoff),
        scale_seconds=span,
        usable_frames=int(len(t)),
        omitted_frames=int((~usable).sum()),
    )
    weights, _, rank, singular = np.linalg.lstsq(temporal_design(t, model), y, rcond=None)
    model.update(weights=weights, rank=int(rank), condition=float(singular[0] / singular[-1]))
    return model


def reconstruct(model, times, reference, phi):
    coefficients = temporal_design(times, model) @ model['weights']
    coefficients = coefficients.reshape(len(times), phi.shape[1], 3)
    return reference + np.einsum('nk,tkd->tnd', phi, coefficients, optimize=True)


def score(prediction, target, valid, observed):
    """Mean error in mm over valid future frames; the observed frame fixes the point set."""
    real = np.concatenate([observed[None], target])
    mask = np.concatenate([np.ones((1, len(observed)), dtype=bool), valid])
    forecast = np.concatenate([observed[None], prediction])
    mean, per_frame, counts = point_errors(forecast, real, mask, 0)
    return mean * 100.0, per_frame[1:] * 100.0, counts[1:]
