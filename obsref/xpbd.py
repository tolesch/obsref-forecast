"""Mesh-free patch XPBD with stable Neo-Hookean constraints (Sec. III-B2).

Each point owns an elastic patch of its 12 nearest rest-state neighbours.
The constraints are C_h = det F - gamma and C_d = sqrt(|F|^2 + eps_d).

References
  [XPBD]  Macklin, Mueller, Chentanez. XPBD: Position-Based Simulation of Compliant Constrained
          Dynamics. Motion in Games 2016.
  [SNH]   Smith, de Goes, Kim. Stable Neo-Hookean Flesh Simulation. ACM Trans. Graph. 2018.
  [MM21]  Macklin, Mueller. A Constraint-Based Formulation of Stable Neo-Hookean Materials.
          Motion, Interaction and Games 2021.
"""

from __future__ import annotations

import numpy as np
import torch


def estimate_sigma(rest, neighbours):
    offsets = rest[neighbours] - rest[:, None, :]
    distances = np.sqrt((offsets * offsets).sum(-1) + 1e-12)
    return float(max(np.median(distances), 1e-6))


def patch_data(rest, neighbours, sigma, eps_b=1e-6):
    """Rest offsets r_ij, weights a_ij and (B_i + eps_B I)^-1."""
    offsets = rest[neighbours] - rest.unsqueeze(1)
    squared_distance = (offsets * offsets).sum(-1)
    weights = torch.exp(-squared_distance / (sigma * sigma))

    B = torch.einsum('nki,nkj,nk->nij', offsets, offsets, weights)
    identity = torch.eye(3, device=rest.device, dtype=rest.dtype)
    B_inverse = torch.linalg.inv(B + eps_b * identity)
    return offsets, weights, B_inverse


def deformation_gradient(x, neighbours, weights, offsets, B_inverse):
    relative = x[neighbours] - x.unsqueeze(1)
    weighted = relative * weights.unsqueeze(-1)
    A = weighted.transpose(-1, -2) @ offsets
    return A @ B_inverse


def cofactor(F):
    """det(F) F^-T = d det(F) / dF, written out entry by entry.

    The polynomial form stays finite for singular and inverted F, which is what makes
    the formulation stable [SNH, MM21].
    """
    F00, F01, F02 = F[..., 0, 0], F[..., 0, 1], F[..., 0, 2]
    F10, F11, F12 = F[..., 1, 0], F[..., 1, 1], F[..., 1, 2]
    F20, F21, F22 = F[..., 2, 0], F[..., 2, 1], F[..., 2, 2]

    def row(a, b, c):
        return torch.stack([a, b, c], dim=-1)

    row0 = row(F11 * F22 - F12 * F21, F12 * F20 - F10 * F22, F10 * F21 - F11 * F20)
    row1 = row(F02 * F21 - F01 * F22, F00 * F22 - F02 * F20, F01 * F20 - F00 * F21)
    row2 = row(F01 * F12 - F02 * F11, F02 * F10 - F00 * F12, F00 * F11 - F01 * F10)
    return torch.stack([row0, row1, row2], dim=-2)


def constraints(F, gamma, eps_d=1e-6):
    """C_h, C_d and their derivatives with respect to F.

    Hydrostatic and deviatoric constraints of [MM21] for the stable Neo-Hookean energy of
    [SNH]; gamma = 1 + mu/lambda is the shift that makes F = I the rest state [SNH].
    """
    det = (F[..., 0, :] * torch.cross(F[..., 1, :], F[..., 2, :], dim=-1)).sum(-1)
    squared_norm = (F * F).sum(dim=(-1, -2))

    C_h = det - gamma
    C_d = torch.sqrt(squared_norm + eps_d)
    dC_d = F / C_d[..., None, None]
    return C_h, C_d, cofactor(F), dC_d


def _multiplier_step(C, multiplier, gradient_norm, compliance):
    """XPBD multiplier update with compliance alpha / dt^2 [XPBD]."""
    denominator = gradient_norm + compliance
    step = -(C + compliance * multiplier) / torch.clamp(denominator, min=1e-12)
    return torch.where(denominator > 1e-12, step, torch.zeros_like(step))


def project_patches(
    x,
    neighbours,
    weights,
    offsets,
    B_inverse,
    inv_mass,
    lambda_h,
    lambda_d,
    dt,
    mu,
    lam,
    gamma,
    eps_d,
    omega,
    max_step,
):
    """One Jacobi XPBD iteration [XPBD] of both constraints over all patches."""
    n = neighbours.shape[0]
    F = deformation_gradient(x, neighbours, weights, offsets, B_inverse)
    C_h, C_d, dC_h, dC_d = constraints(F, gamma, eps_d)

    B_inverse_t = B_inverse.transpose(-1, -2)
    grad_h = torch.einsum('nij,nkj,nk->nki', dC_h @ B_inverse_t, offsets, weights)
    grad_d = torch.einsum('nij,nkj,nk->nki', dC_d @ B_inverse_t, offsets, weights)
    grad_h_self = -grad_h.sum(dim=1)
    grad_d_self = -grad_d.sum(dim=1)

    inv_mass_neighbours = inv_mass[neighbours]
    norm_h = (inv_mass_neighbours * (grad_h * grad_h).sum(-1)).sum(-1) + inv_mass * (
        grad_h_self * grad_h_self
    ).sum(-1)
    norm_d = (inv_mass_neighbours * (grad_d * grad_d).sum(-1)).sum(-1) + inv_mass * (
        grad_d_self * grad_d_self
    ).sum(-1)

    compliance_h = ((1.0 / lam) if lam > 0 else 0.0) / (dt * dt)
    compliance_d = ((1.0 / mu) if mu > 0 else 0.0) / (dt * dt)
    step_h = _multiplier_step(C_h, lambda_h, norm_h, compliance_h)
    step_d = _multiplier_step(C_d, lambda_d, norm_d, compliance_d)

    free = (inv_mass > 0).to(step_h.dtype)
    step_h = step_h * free
    step_d = step_d * free

    dx_self = inv_mass.unsqueeze(-1) * (
        step_h.unsqueeze(-1) * grad_h_self + step_d.unsqueeze(-1) * grad_d_self
    )
    dx_neighbours = inv_mass_neighbours.unsqueeze(-1) * (
        step_h.view(n, 1, 1) * grad_h + step_d.view(n, 1, 1) * grad_d
    )
    dx = dx_self.index_add(0, neighbours.reshape(-1), dx_neighbours.reshape(-1, 3))

    if omega != 1.0:
        dx = omega * dx
    if max_step is not None:
        length = dx.norm(dim=-1, keepdim=True) + 1e-12
        dx = dx * torch.clamp(max_step / length, max=1.0)
    return x + dx, lambda_h + step_h, lambda_d + step_d


def soft_attach(x, ids, targets, stiffness, inv_mass):
    """Move x[ids] a fraction `stiffness` toward the targets (Eq. 3)."""
    if torch.is_tensor(stiffness) and stiffness.dim() > 0:
        stiffness = stiffness.unsqueeze(-1)
    delta = (targets - x[ids]) * stiffness
    free = (inv_mass[ids] > 0).to(x.dtype).unsqueeze(-1)
    return x.index_add(0, ids, delta * free)
