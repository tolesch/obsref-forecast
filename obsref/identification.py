"""Fitting the scene parameters on the observed prefix (Sec. III-B3).

30 warmup epochs on the raw trajectory error, then 60 epochs on the
observation-referenced error. objective='joint' fits a periodic residual
together with the physics (the ablation of Sec. IV-D).
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .model import SceneModel
from .residual import laplacian_modes

LEARNING_RATE = 0.03
RESIDUAL_LEARNING_RATE = 0.02
GRADIENT_CLIP = 0.5


class PrefixObservations:
    def __init__(self, data, end):
        self.real = torch.as_tensor(data['real'][: end + 1], device='cuda', dtype=torch.float32)
        valid = torch.as_tensor(data['valid'][: end + 1], device='cuda')
        frames = torch.arange(end + 1, device='cuda')[:, None]
        last = torch.where(valid, frames, -1).max(0).values
        self.mask = valid & (last >= 0)[None]
        self.last = last.clamp_min(0)
        self.points = torch.arange(self.real.shape[1], device='cuda')
        self.observed = self.real[self.last, self.points]

    def at_last_observation(self, trajectory):
        return trajectory[self.last, self.points]

    def referenced(self, physics, periodic=None):
        prediction = physics + (self.observed - self.at_last_observation(physics))[None]
        if periodic is not None:
            prediction = prediction + periodic - self.at_last_observation(periodic)[None]
        return prediction

    def loss(self, prediction):
        error = (prediction - self.real).square().sum(-1)
        return torch.where(self.mask, error, 0).sum() / self.mask.sum()


def dominant_frequency(coefficients):
    """Grid frequency with the highest Fourier power of the centred coefficients."""
    grid = np.linspace(1 / 200.0, 1 / 80.0, 512)
    frames = np.arange(len(coefficients))
    centered = coefficients - coefficients.mean(0)
    powers = []
    for frequency in grid:
        wave = np.exp(-2j * np.pi * frequency * frames)
        powers.append((np.abs(np.einsum('t,tkd->kd', wave, centered)) ** 2).sum())
    return float(grid[np.argmax(powers)])


class PeriodicResidual:
    def __init__(self, model, data, prefix, horizon, checkpoint_frames):
        modes = laplacian_modes(data['rest'], 12, 32)[0]
        self.basis = torch.as_tensor(modes, device='cuda', dtype=torch.float32)
        with torch.no_grad():
            physics = model.rollout(len(prefix.real) - 1, checkpoint_frames)
            residual = torch.where(prefix.mask[..., None], prefix.real - physics, 0.0)
            coefficients = torch.einsum('nk,tnd->tkd', self.basis, residual).cpu().numpy()
        self.frequency = dominant_frequency(coefficients)

        frames = torch.arange(horizon + 1, device='cuda', dtype=torch.float32)
        harmonics = torch.arange(1, 3, device='cuda', dtype=torch.float32)
        angle = 2 * np.pi * self.frequency * frames[:, None] * harmonics[None]
        self.design = torch.cat([angle.cos(), angle.sin()], 1)
        self.coefficients = torch.nn.Parameter(torch.zeros(32, 3, 4, device='cuda'))

    def __call__(self, frames):
        return torch.einsum('nk,th,kdh->tnd', self.basis, self.design[:frames], self.coefficients)


def perturb(model, jitter, seed):
    generator = torch.Generator(device='cuda').manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(jitter * torch.randn(p.shape, device='cuda', generator=generator))


def identify(
    data,
    objective='offset',
    epochs=90,
    warmup=30,
    seed=0,
    jitter=0.0,
    compile_iteration=True,
    checkpoint_frames=8,
    log=print,
):
    """Fit on frames 0..fit_end and roll out over the whole jaw trajectory.

    data['real'] may stop at fit_end. Returns the model and a result dictionary.
    """
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    end = int(data['fit_end'])
    horizon = len(data['tool']) - 1
    prefix = PrefixObservations(data, end)

    model = SceneModel(data, compile_iteration=compile_iteration)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        default = model.rollout(horizon, checkpoint_frames).cpu().numpy()
    if jitter:
        perturb(model, jitter, seed)

    params = list(model.parameters())
    residual = None
    history = []
    start = time.perf_counter()
    for phase, n_epochs in [('warmup', min(warmup, epochs)), (objective, max(0, epochs - warmup))]:
        if not n_epochs:
            continue
        if phase == 'joint':
            residual = PeriodicResidual(model, data, prefix, horizon, checkpoint_frames)
            phase_params = params + [residual.coefficients]
            optimizer = torch.optim.Adam(
                [
                    dict(params=params, lr=LEARNING_RATE),
                    dict(params=[residual.coefficients], lr=RESIDUAL_LEARNING_RATE),
                ]
            )
        else:
            phase_params = params
            optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)

        best_loss, best = float('inf'), None
        for epoch in range(n_epochs):
            optimizer.zero_grad(set_to_none=True)
            physics = model.rollout(end, checkpoint_frames)
            if phase in ('warmup', 'raw'):
                prediction = physics
            elif phase == 'joint':
                prediction = prefix.referenced(physics, residual(end + 1))
            else:
                prediction = prefix.referenced(physics)

            loss = prefix.loss(prediction)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite {phase} loss')
            value = float(loss.detach())
            if value < best_loss:
                best_loss, best = value, [p.detach().clone() for p in phase_params]

            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                phase_params, GRADIENT_CLIP, error_if_nonfinite=True
            )
            optimizer.step()

            history.append(
                dict(phase=phase, epoch=epoch + 1, loss=value, gradient_norm=float(norm))
            )
            if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == n_epochs:
                log(f'  {phase} {epoch + 1:3d}  loss {value:.7g}  grad {float(norm):.3g}')

        with torch.no_grad():
            for p, value in zip(phase_params, best):
                p.copy_(value)
    training_seconds = time.perf_counter() - start

    with torch.no_grad():
        identified = model.rollout(horizon, checkpoint_frames)
        if residual is not None:
            periodic = prefix.referenced(identified, residual(horizon + 1)).cpu().numpy()

    result = dict(
        fit_end=end,
        objective=objective,
        seed=seed,
        jitter=jitter,
        default_raw=default,
        identified_raw=identified.cpu().numpy(),
        anchor=model.attachment().detach().cpu().numpy(),
        rigidity=model.rigidity().detach().cpu().numpy(),
        radius=model.radius().detach().cpu().numpy(),
        node_ids=model.nodes.cpu().numpy(),
        grip=float(model.grip()),
        history=history,
        training_seconds=training_seconds,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    if residual is not None:
        result.update(
            identified_periodic=periodic,
            frequency_cycles_per_frame=residual.frequency,
            harmonic_coefficients=residual.coefficients.detach().cpu().numpy(),
            harmonic_basis=residual.basis.cpu().numpy(),
        )
    return model, result
