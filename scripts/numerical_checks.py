"""Numerical validation (Sec. V-A, V-E). Parts 2-4 need a CUDA GPU.

  python scripts/numerical_checks.py

1. Constraint derivatives against autograd and finite differences (float64).
2. Rollout gradients against directional finite differences (float64). The
   gradient values depend on the PyTorch/CUDA build; the check is the agreement.
3. Float32 replay of the first 80 frames of the pilot fits against the saved
   trajectories. GPU reductions make the discrepancy vary from run to run.
4. Forward simulation speed after compilation warmup.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from obsref.data import CHECKPOINTS, load_clip, tags # noqa: E402
from obsref.model import SceneModel # noqa: E402
from obsref.xpbd import cofactor, constraints # noqa: E402

CASES = {
    'rest': np.eye(3),
    'compression': np.eye(3) * 0.8,
    'stretch': np.diag([1.3, 1.1, 1.0]),
    'shear': np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    'near_singular': np.diag([1.0, 0.9, 1e-5]),
    'rank_two': np.diag([1.0, 0.9, 0.0]),
    'inverted': np.diag([1.0, 0.9, -0.2]),
}


def max_abs(a, b):
    return float((a - b).abs().max())


def rotation_about_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return torch.tensor([[[c, -s, 0], [s, c, 0], [0, 0, 1.0]]], dtype=torch.float64)


def finite_difference_dCd(F, gamma, step=1e-6):
    estimate = torch.zeros(9, dtype=torch.float64)
    for j in range(9):
        delta = torch.zeros(9, dtype=torch.float64)
        delta[j] = step
        delta = delta.reshape(1, 3, 3)
        plus = constraints(F + delta, gamma)[1]
        minus = constraints(F - delta, gamma)[1]
        estimate[j] = (plus - minus).sum() / (2 * step)
    return estimate.reshape(1, 3, 3)


def constraint_derivatives(gamma=2.0):
    Q = rotation_about_z(0.4)
    worst = dict(jacobian=0.0, finite_difference=0.0, rotation=0.0, stress=0.0, stress_autograd=0.0)
    for name, array in CASES.items():
        F = torch.tensor(array[None], dtype=torch.float64, requires_grad=True)
        C_h, C_d, dC_h, dC_d = constraints(F, gamma)
        autograd_h = torch.autograd.grad(C_h.sum(), F, retain_graph=True)[0]
        autograd_d = torch.autograd.grad(C_d.sum(), F, retain_graph=True)[0]

        energy = 0.5 * (C_h.square() + C_d.square()).sum()
        stress = torch.autograd.grad(energy, F, create_graph=True)[0]
        constraint_stress = C_h[..., None, None] * dC_h + C_d[..., None, None] * dC_d
        assert torch.isfinite(torch.autograd.grad(stress.sum(), F)[0]).all(), name

        rotated_h, rotated_d, _, _ = constraints(Q @ F.detach(), gamma)
        worst['jacobian'] = max(
            worst['jacobian'], max_abs(dC_h, autograd_h), max_abs(dC_d, autograd_d)
        )
        worst['finite_difference'] = max(
            worst['finite_difference'],
            max_abs(finite_difference_dCd(F.detach(), gamma), dC_d.detach()),
        )
        worst['rotation'] = max(
            worst['rotation'], max_abs(rotated_h, C_h.detach()), max_abs(rotated_d, C_d.detach())
        )
        worst['stress_autograd'] = max(worst['stress_autograd'], max_abs(constraint_stress, stress))

    for stretch in np.linspace(0.5, 1.5, 101):
        F = torch.diag(torch.tensor([stretch, 1.0, 1.0], dtype=torch.float64))[None]
        C_h, C_d, dC_h, dC_d = constraints(F, gamma)
        constraint_stress = C_h[..., None, None] * dC_h + C_d[..., None, None] * dC_d
        snh_stress = (torch.linalg.det(F) - 2)[..., None, None] * cofactor(F) + F
        worst['stress'] = max(worst['stress'], max_abs(constraint_stress, snh_stress))

    ok = (
        worst['jacobian'] < 1e-10
        and worst['finite_difference'] < 1e-5
        and worst['rotation'] < 1e-8
        and worst['stress'] < 1e-12
        and worst['stress_autograd'] < 1e-10
    )
    return ok, worst


def rollout_gradients(tag='p2_6_grasp_a', step=1e-5):
    data = load_clip(tag)
    model = SceneModel(data, dtype=torch.float64)
    real = torch.as_tensor(data['real'][:3], device='cuda', dtype=torch.float64)
    valid = torch.as_tensor(data['valid'][:3], device='cuda')

    def loss():
        return torch.where(valid[..., None], (model.rollout(2) - real).square(), 0.0).mean()

    gradients = torch.autograd.grad(loss(), list(model.parameters()))
    generator = torch.Generator(device='cuda').manual_seed(8051)
    rows = []
    for (name, parameter), gradient in zip(model.named_parameters(), gradients):
        direction = torch.randn(
            parameter.shape, device='cuda', dtype=torch.float64, generator=generator
        )
        direction = direction / direction.norm()
        original = parameter.detach().clone()
        with torch.no_grad():
            parameter.copy_(original + step * direction)
            plus = float(loss())
            parameter.copy_(original - step * direction)
            minus = float(loss())
            parameter.copy_(original)
        finite_difference = (plus - minus) / (2 * step)
        analytic = float((gradient * direction).sum())
        rows.append((name, analytic, finite_difference, abs(finite_difference - analytic)))
    return all(r[3] < 1e-8 for r in rows), rows


def released_model(tag):
    model = SceneModel(load_clip(tag), compile_iteration=True)
    state = torch.load(
        CHECKPOINTS / 'main' / tag / 'model.pt', map_location='cuda', weights_only=True
    )
    model.load_state_dict(state)
    return model


def replay(transitions=80):
    worst = 0.0
    for tag in tags(pilots_only=True):
        model = released_model(tag)
        end = min(transitions, len(model.targets) - 1)
        with h5py.File(CHECKPOINTS / 'main' / tag / 'result.h5', 'r') as f:
            saved = f['identified_raw'][: end + 1]
        with torch.no_grad():
            runs = [model.rollout(end).cpu().numpy() for _ in range(4)]
            model.iteration_fn = model.iteration
            runs.append(model.rollout(end).cpu().numpy())
        worst = max(worst, *(float(np.abs(run - saved).max()) for run in runs))
    return worst


def simulation_speed(transitions=80, repeats=5):
    rates = []
    for tag in tags(pilots_only=True):
        model = released_model(tag)
        with torch.no_grad():
            model.rollout(transitions)
            seconds = []
            for _ in range(repeats):
                torch.cuda.synchronize()
                start = time.perf_counter()
                model.rollout(transitions)
                torch.cuda.synchronize()
                seconds.append(time.perf_counter() - start)
        rates.append(transitions / float(np.median(seconds)))
    return float(np.median(rates))


def main():
    ok1, worst = constraint_derivatives()
    print(
        f"1. constraint derivatives: {'pass' if ok1 else 'FAIL'}  "
        f"(max Jacobian error {worst['jacobian']:.1e}, "
        f"finite difference {worst['finite_difference']:.1e}, "
        f"rotation {worst['rotation']:.1e}, "
        f"stress vs autograd {worst['stress_autograd']:.1e}, "
        f"vs SNH reference {worst['stress']:.1e})"
    )

    ok2, rows = rollout_gradients()
    print(f"2. rollout gradients vs finite differences: {'pass' if ok2 else 'FAIL'}")
    for name, analytic, finite_difference, error in rows:
        print(
            f'   {name:11s} autograd {analytic:+.6e}  '
            f'finite difference {finite_difference:+.6e}  |error| {error:.1e}'
        )

    print(
        f'3. float32 replay of the saved pilot fits: max discrepancy {replay():.2e} solver units '
        f'(paper: up to 3.89e-5; varies run to run)'
    )
    print(
        f'4. simulation speed after compilation warmup: {simulation_speed():.0f} frames/s '
        f'(paper: about 131 on an RTX 4070 SUPER)'
    )
    sys.exit(0 if ok1 and ok2 else 1)


if __name__ == '__main__':
    main()
