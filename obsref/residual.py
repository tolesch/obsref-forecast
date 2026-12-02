"""Observation-referenced periodic residual (Sec. III-C, IV-D).

With the physics fixed, the remaining error is modelled with 32 graph-Laplacian
modes, each with two harmonics of one shared frequency, Eq. (8). The correction
is referenced like the physics and scaled by alpha, Eq. (9).

References
  Vallet, Levy. Spectral Geometry Processing with Manifold Harmonics. Computer Graphics
    Forum 2008 (Laplacian eigenvectors as a smooth spatial basis).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

from .forecast import at_frames, last_observation
from .metrics import point_errors

MODES = 32
FREQUENCY_GRID = np.linspace(1 / 200.0, 1 / 80.0, 512)
RIDGE_GRID = [0.0, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
WEIGHT_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
TRAINING_FRACTION = 0.7


def knn_laplacian(points, k):
    n = len(points)
    nearest = cKDTree(points).query(points, k=k + 1)[1][:, 1:]
    rows = np.repeat(np.arange(n), k)
    adjacency = csr_matrix((np.ones(n * k), (rows, nearest.reshape(-1))), shape=(n, n))
    adjacency = adjacency + adjacency.T
    adjacency.data[:] = 1.0
    return diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency


def laplacian_modes(rest, k=12, modes=MODES):
    """Eigenvectors of the kNN graph Laplacian with the smallest eigenvalues (Vallet, Levy)."""
    laplacian = knn_laplacian(rest, k)
    values, vectors = eigsh(laplacian.astype(np.float64), k=modes, sigma=-1e-6, which='LM')
    order = np.argsort(values)
    return vectors[:, order].astype(np.float32), values[order]


def waves(frames, frequency):
    angle = 2 * np.pi * frequency * np.arange(frames)[:, None] * np.arange(1, 3)[None]
    return np.concatenate([np.cos(angle), np.sin(angle)], axis=1)


def frequency_from_prefix(real, valid, raw, phi):
    """Grid frequency with the highest Fourier power of the residual's mode coefficients."""
    residual = np.where(valid[..., None], real - raw, 0.0)
    coefficients = np.einsum('nk,tnd->tkd', phi, residual, optimize=True)
    coefficients -= coefficients.mean(0)

    transform = np.exp(-2j * np.pi * FREQUENCY_GRID[:, None] * np.arange(len(real))[None])
    power = (np.abs(transform @ coefficients.reshape(len(real), -1)) ** 2).sum(1)
    best = int(np.argmax(power))
    info = dict(
        grid_index=best,
        boundary=best in (0, len(FREQUENCY_GRID) - 1),
        period_frames=float(1 / FREQUENCY_GRID[best]),
        power=float(power[best]),
    )
    return float(FREQUENCY_GRID[best]), info


def referenced_base(raw, real, valid):
    """Physics referenced to the last observation in the given prefix, and those frames."""
    observed, ids = last_observation(real, valid, len(real) - 1)
    base = raw + (observed - at_frames(raw, ids))[None]
    return base, ids


def normal_system(real, valid, raw, phi, frequency):
    """Masked normal equations of the referenced residual fit."""
    base, ids = referenced_base(raw, real, valid)
    mask = valid & (ids >= 0)[None]
    residual = np.where(mask[..., None], real - base, 0.0)

    temporal = waves(len(real), frequency)
    delta = temporal[:, None, :] - temporal[np.maximum(ids, 0)][None]
    gram_per_point = np.einsum('tn,tnh,tnj->nhj', mask, delta, delta, optimize=True)
    rhs_per_point = np.einsum('tnh,tnd->nhd', delta, residual, optimize=True)

    size = phi.shape[1] * 4
    gram = np.einsum('nk,nhj,nl->khlj', phi, gram_per_point, phi, optimize=True).reshape(size, size)
    gram = (gram + gram.T) / 2
    rhs = np.einsum('nk,nhd->khd', phi, rhs_per_point, optimize=True).reshape(len(gram), 3)

    count = int(mask.sum())
    if not count:
        raise ValueError('No valid residual fitting observations')
    return dict(gram=gram, rhs=rhs, count=count, zero_mse=float((residual**2).sum() / count))


def least_squares(system, ridge):
    """Trace-scaled ridge solution; ridge = 0 gives the minimum-norm solution."""
    gram, rhs = system['gram'], system['rhs']
    values, vectors = np.linalg.eigh(gram)
    if ridge == 0:
        keep = values > max(float(values[-1]), 0.0) * 1e-12
        inverse = np.divide(1.0, values, out=np.zeros_like(values), where=keep)
    else:
        scale = float(np.trace(gram) / len(gram))
        inverse = 1 / (np.maximum(values, 0) + ridge * scale)
    beta = vectors @ (inverse[:, None] * (vectors.T @ rhs))
    return beta.reshape(-1, 4, 3)


def adam_coefficients(system, epochs=60, lr=0.02):
    """Coefficient-only Adam on the same quadratic, matched to the joint schedule."""
    import torch

    torch.set_num_threads(1)
    gram = torch.as_tensor(system['gram'], dtype=torch.float64)
    rhs = torch.as_tensor(system['rhs'], dtype=torch.float64)
    beta = torch.nn.Parameter(torch.zeros_like(rhs))
    optimizer = torch.optim.Adam([beta], lr=lr)

    best_loss, best = float('inf'), None
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        quadratic = (beta * (gram @ beta)).sum() - 2 * (beta * rhs).sum()
        loss = system['zero_mse'] + quadratic / system['count']
        if float(loss.detach()) < best_loss:
            best_loss, best = float(loss.detach()), beta.detach().numpy().copy()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([beta], 0.5, error_if_nonfinite=True)
        optimizer.step()
    return best.reshape(-1, 4, 3)


def correction(phi, beta, frequency, frames, reference_ids):
    """r_i(t) - r_i(t_i*); zero for points never observed in the prefix."""
    trajectory = np.einsum('nk,th,khd->tnd', phi, waves(frames, frequency), beta, optimize=True)
    trajectory -= at_frames(trajectory, reference_ids)[None]
    trajectory[:, reference_ids < 0] = 0
    return trajectory


def prediction(raw, real_prefix, valid_prefix, phi, beta, frequency, weight=1.0):
    """Eq. (9): referenced physics plus alpha times the referenced correction."""
    base, ids = referenced_base(raw, real_prefix, valid_prefix)
    if weight == 0:
        return base
    return base + weight * correction(phi, beta, frequency, len(raw), ids)


def select(real, valid, raw, phi):
    """Choose ridge and alpha on a 70/30 split of the observed prefix.

    Ties go to the lower score, then the smaller alpha, then the larger ridge.
    """
    split = max(2, int(TRAINING_FRACTION * len(real)) - 1)
    train_real, train_valid, train_raw = real[: split + 1], valid[: split + 1], raw[: split + 1]
    frequency, info = frequency_from_prefix(train_real, train_valid, train_raw, phi)
    system = normal_system(train_real, train_valid, train_raw, phi, frequency)

    candidates = []
    for ridge in RIDGE_GRID:
        beta = least_squares(system, ridge)
        for weight in WEIGHT_GRID:
            forecast = prediction(raw, train_real, train_valid, phi, beta, frequency, weight)
            score = point_errors(forecast, real, valid, split)[0]
            candidates.append(dict(ridge=ridge, weight=weight, score=score))
    chosen = min(candidates, key=lambda c: (c['score'], c['weight'], -c['ridge']))
    return dict(
        split=split,
        frequency=frequency,
        frequency_info=info,
        candidates=candidates,
        selected=chosen,
    )
