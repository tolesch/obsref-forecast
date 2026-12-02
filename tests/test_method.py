"""Unit tests of the method components (CPU, no data needed)."""

import numpy as np
import pytest
import torch

from obsref.forecast import last_observation, referenced
from obsref.metrics import cluster_bootstrap, point_errors
from obsref.passive import temporal_fit
from obsref.residual import correction, least_squares, normal_system, prediction
from obsref.shape_matching import polar_rotation
from obsref.xpbd import cofactor, constraints, deformation_gradient, patch_data

torch.manual_seed(0)


def random_F(n=16):
    return torch.eye(3, dtype=torch.float64) + 0.3 * torch.randn(n, 3, 3, dtype=torch.float64)


def test_cofactor_is_det_times_inverse_transpose():
    F = random_F()
    expected = torch.linalg.det(F)[:, None, None] * torch.linalg.inv(F).transpose(-1, -2)
    assert torch.allclose(cofactor(F), expected, atol=1e-10)


@pytest.mark.parametrize(
    'F',
    [
        torch.eye(3),
        torch.diag(torch.tensor([1.0, 0.9, 0.0])),
        torch.diag(torch.tensor([1.0, 0.9, -0.2])),
    ],
    ids=['rest', 'rank_two', 'inverted'],
)
def test_constraint_gradients_match_autograd(F):
    F = torch.cat([F[None].double(), random_F(4)]).requires_grad_(True)
    Ch, Cd, dCh, dCd = constraints(F, gamma=2.0)
    assert torch.allclose(dCh, torch.autograd.grad(Ch.sum(), F, retain_graph=True)[0], atol=1e-10)
    assert torch.allclose(dCd, torch.autograd.grad(Cd.sum(), F)[0], atol=1e-10)


def test_constraint_energy_is_stable_neo_hookean_stress():
    F = random_F()
    Ch, Cd, dCh, dCd = constraints(F, gamma=2.0)
    stress = Ch[:, None, None] * dCh + Cd[:, None, None] * dCd
    reference = (torch.linalg.det(F) - 2)[:, None, None] * cofactor(F) + F
    assert torch.allclose(stress, reference, atol=1e-12)


def test_deformation_gradient_recovers_affine_map():
    rest = torch.rand(200, 3, dtype=torch.float64)
    nbrs = torch.cdist(rest, rest).argsort(1)[:, 1:13]
    r0, w, binv = patch_data(rest, nbrs, sigma=0.1, eps_b=1e-12)
    A = random_F(1)[0]
    F = deformation_gradient(
        rest @ A.T + torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64), nbrs, w, r0, binv
    )
    assert torch.allclose(F, A.expand_as(F), atol=1e-8)


def test_polar_rotation_returns_the_rotation_factor():
    R = torch.linalg.qr(torch.randn(8, 3, 3, dtype=torch.float64))[0]
    R = R * torch.sign(torch.linalg.det(R))[:, None, None]
    S = torch.diag_embed(torch.rand(8, 3, dtype=torch.float64) + 0.5)
    assert torch.allclose(polar_rotation(R @ S), R, atol=1e-10)


def test_referenced_forecast_starts_at_each_points_last_observation():
    rng = np.random.default_rng(0)
    real, sim = rng.normal(size=(10, 5, 3)), rng.normal(size=(10, 5, 3))
    valid = np.ones((10, 5), bool)
    valid[5:, 2] = False # point 2 last observed at frame 4
    valid[:, 4] = False # point 4 never observed
    obs, ids = last_observation(real, valid, 6)
    assert ids.tolist() == [6, 6, 4, 6, -1]
    pred = referenced(sim, real, valid, 6)
    for n in range(4):
        assert np.allclose(pred[ids[n], n], real[ids[n], n])
        assert np.allclose(pred[:, n] - pred[ids[n], n], sim[:, n] - sim[ids[n], n])


def test_point_errors_score_only_future_points_seen_in_the_prefix():
    real = np.zeros((6, 3, 3))
    pred = np.ones((6, 3, 3))
    valid = np.ones((6, 3), bool)
    valid[:4, 2] = False # point 2 appears only after the cutoff
    pred[:4] = 100.0 # prefix errors must be ignored
    mean, per_frame, counts = point_errors(pred, real, valid, 3)
    assert mean == pytest.approx(np.sqrt(3))
    assert counts.tolist() == [0, 0, 0, 0, 2, 2]


def test_cluster_bootstrap_is_reproducible():
    rows = [dict(surgery=f's{i % 4}', a=1.0 + 0.1 * i, b=1.2) for i in range(12)]
    first, second = cluster_bootstrap(rows, 'a', 'b', count=500), cluster_bootstrap(
        rows, 'a', 'b', count=500
    )
    assert first == second
    assert first['ci95'][0] <= first['median_ratio'] <= first['ci95'][1]
    assert first['n_surgeries'] == 4


def test_residual_least_squares_recovers_a_periodic_residual():
    rng = np.random.default_rng(1)
    frames, points, modes = 120, 40, 3
    phi = np.linalg.qr(rng.normal(size=(points, modes)))[0]
    beta = rng.normal(size=(modes, 4, 3))
    frequency = 1 / 90
    raw = np.cumsum(rng.normal(scale=0.01, size=(frames, points, 3)), axis=0)
    periodic = np.einsum(
        'nk,th,khd->tnd',
        phi,
        np.concatenate(
            [
                np.cos(2 * np.pi * frequency * np.arange(frames)[:, None] * [1, 2]),
                np.sin(2 * np.pi * frequency * np.arange(frames)[:, None] * [1, 2]),
            ],
            axis=1,
        ),
        beta,
    )
    real = raw + 0.5 + periodic
    valid = np.ones((frames, points), bool)
    end = 80
    system = normal_system(real[: end + 1], valid[: end + 1], raw[: end + 1], phi, frequency)
    fitted = least_squares(system, 0.0)
    assert np.allclose(fitted, beta, atol=1e-8)
    pred = prediction(raw, real[: end + 1], valid[: end + 1], phi, fitted, frequency)
    assert np.allclose(pred, real, atol=1e-8)
    assert np.allclose(correction(phi, fitted, frequency, frames, np.full(points, end))[end], 0)


def test_passive_frequency_estimate_finds_the_breathing_rate():
    times = np.arange(0, 30, 1 / 30)
    coeff = np.sin(2 * np.pi * 0.3 * times)[:, None, None] * np.ones((1, 4, 3))
    model = temporal_fit(coeff, times, times[-1])
    assert model['frequency_hz'] == pytest.approx(0.3, abs=0.01)
    assert not model['at_band_edge']
