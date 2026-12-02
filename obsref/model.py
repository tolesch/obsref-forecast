"""Scene-specific surface model (Sec. III-B).

Every frame runs 20 iterations of: attachment, regional shape matching, elasticity,
grasp. Learnable parameters (2M + N + 1):

  raw_rigid  (M,)  rigidity     0.5 sigmoid(raw_rigid)
  log_radius (M,)  region scale exp(log_radius)
  raw_anchor (N,)  attachment   sigmoid(raw_anchor)
  raw_grip   ()    grip         0.05 + 0.95 sigmoid(raw_grip)
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.checkpoint import checkpoint

from .shape_matching import build_scaffold, polar_rotation
from .xpbd import estimate_sigma, patch_data, project_patches, soft_attach

N_NODES = 96
MEMBERSHIPS = 8
NEIGHBOURS = 12
ITERATIONS = 20
DT = 1 / 240.0
MU = LAM = 1.0
OMEGA = 0.2
MAX_STEP = 0.005

INITIAL_RIGIDITY = 0.15
INITIAL_RADIUS = 0.15
INITIAL_ATTACHMENT = 0.05
INITIAL_GRIP = 0.6


def logit(x):
    return math.log(x / (1 - x))


def grasp_targets(real, tool, rotations, grasp_ids):
    """Grasped points keep their initial offset to the jaw."""
    grasped = real[0, grasp_ids]
    jaw = tool + (grasped.mean(0) - tool[0])[None]
    offsets = (grasped - jaw[0]) @ rotations[0]
    return jaw[:, None] + torch.einsum('tij,gj->tgi', rotations, offsets)


class SceneModel(torch.nn.Module):
    def __init__(
        self,
        data,
        device='cuda',
        dtype=torch.float32,
        compile_iteration=False,
        iterations=ITERATIONS,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.gamma = 1.0 + MU / LAM
        self.iterations = iterations
        self.n = len(data['rest'])
        self.m = min(N_NODES, self.n)

        def tensor(x, kind=dtype):
            return torch.as_tensor(x, dtype=kind, device=device)

        rest = data['rest'].astype(np.float32)
        neighbours = cKDTree(rest).query(rest, k=NEIGHBOURS + 1)[1][:, 1:]
        sigma = estimate_sigma(rest, neighbours)
        (members, regions), nodes, distance = build_scaffold(rest, self.m, MEMBERSHIPS, seed=0)

        self.register_buffer('rest', tensor(rest))
        self.register_buffer('invm', tensor(data['inv_mass']))
        self.register_buffer('free', (self.invm > 0).to(dtype)[:, None])
        self.register_buffer('nbrs', tensor(neighbours, torch.long))
        self.register_buffer('mem', tensor(members, torch.long))
        self.register_buffer('reg', tensor(regions, torch.long))
        self.register_buffer('dist', tensor(distance))
        self.register_buffer('nodes', tensor(nodes, torch.long))
        self.register_buffer('gids', tensor(data['grasp_ids'], torch.long))
        if not self.gids.numel():
            raise ValueError('No observed annotated grasp points')

        real = tensor(data['real'])
        self.register_buffer('x0', real[0])
        targets = grasp_targets(real, tensor(data['tool']), tensor(data['tool_R']), self.gids)
        self.register_buffer('targets', targets)

        r0, weights, binv = patch_data(self.rest, self.nbrs, sigma, 1e-6)
        self.register_buffer('r0', r0)
        self.register_buffer('weights', weights)
        self.register_buffer('binv', binv)

        def parameter(shape, value):
            return torch.nn.Parameter(torch.full(shape, value, device=device, dtype=dtype))

        self.raw_rigid = parameter((self.m,), logit(INITIAL_RIGIDITY / 0.5))
        self.log_radius = parameter((self.m,), math.log(INITIAL_RADIUS))
        self.raw_anchor = parameter((self.n,), logit(INITIAL_ATTACHMENT))
        grip = logit((INITIAL_GRIP - 0.05) / 0.95)
        self.raw_grip = torch.nn.Parameter(torch.tensor(grip, device=device, dtype=dtype))

        if compile_iteration:
            self.iteration_fn = torch.compile(self.iteration, options={'triton.cudagraphs': False})
        else:
            self.iteration_fn = self.iteration

    def rigidity(self):
        return 0.5 * self.raw_rigid.sigmoid()

    def attachment(self):
        return self.raw_anchor.sigmoid()

    def grip(self):
        return 0.05 + 0.95 * self.raw_grip.sigmoid()

    def radius(self):
        return self.log_radius.exp()

    def zeros(self, *shape):
        return torch.zeros(*shape, dtype=self.dtype, device=self.device)

    def prepare(self):
        """Region quantities that depend on the parameters but not on the state."""
        rigidity, anchor, grip = self.rigidity(), self.attachment(), self.grip()
        radii = self.radius()[self.reg]
        weights = torch.exp(-self.dist.square() / (2 * radii.square()))

        count = self.zeros(self.m).index_add(0, self.reg, weights).clamp(min=1e-8)
        rest_members = self.rest[self.mem]
        rest_centroid = self.zeros(self.m, 3).index_add(
            0, self.reg, weights[:, None] * rest_members
        )
        rest_centroid = rest_centroid / count[:, None]
        rest_shape = rest_members - rest_centroid[self.reg]

        weight_sum = self.zeros(self.n).index_add(0, self.mem, weights)
        inv_weight = torch.where(weight_sum > 1e-8, 1 / weight_sum, torch.zeros_like(weight_sum))
        point_rigidity = self.zeros(self.n).index_add(0, self.mem, weights * rigidity[self.reg])
        point_rigidity = point_rigidity * inv_weight
        return anchor, grip, weights, count, rest_shape, inv_weight, point_rigidity

    def attach(self, x, anchor):
        return x + anchor[:, None] * (self.rest - x) * self.free

    def match_shapes(self, x, weights, count, rest_shape, inv_weight, point_rigidity):
        """Region goals c + R (X - c_rest) from shape matching (Mueller et al. 2005), blended
        over overlapping regions as in FastLSM (Rivers and James 2007)."""
        centroid = self.zeros(self.m, 3).index_add(0, self.reg, weights[:, None] * x[self.mem])
        centroid = centroid / count[:, None]
        current_shape = x[self.mem] - centroid[self.reg]

        outer = weights[:, None, None] * current_shape[:, :, None] * rest_shape[:, None, :]
        covariance = self.zeros(self.m, 3, 3).index_add(0, self.reg, outer)
        rotation = polar_rotation(covariance)

        goals = centroid[self.reg] + torch.einsum('pij,pj->pi', rotation[self.reg], rest_shape)
        blended = torch.zeros_like(x).index_add(0, self.mem, weights[:, None] * goals)
        blended = blended * inv_weight[:, None]
        return x + point_rigidity[:, None] * (blended - x) * self.free

    def iteration(
        self,
        x,
        lambda_h,
        lambda_d,
        target,
        anchor,
        grip,
        weights,
        count,
        rest_shape,
        inv_weight,
        point_rigidity,
    ):
        x = self.attach(x, anchor)
        x = self.match_shapes(x, weights, count, rest_shape, inv_weight, point_rigidity)
        x, lambda_h, lambda_d = project_patches(
            x,
            self.nbrs,
            self.weights,
            self.r0,
            self.binv,
            self.invm,
            lambda_h,
            lambda_d,
            DT,
            MU,
            LAM,
            self.gamma,
            1e-6,
            OMEGA,
            MAX_STEP,
        )
        x = soft_attach(x, self.gids, target, grip, self.invm)
        return x, lambda_h, lambda_d

    def step(self, x, target, prepared):
        lambda_h = torch.zeros(self.n, dtype=self.dtype, device=self.device)
        lambda_d = torch.zeros_like(lambda_h)
        for _ in range(self.iterations):
            x, lambda_h, lambda_d = self.iteration_fn(x, lambda_h, lambda_d, target, *prepared)
        return x

    def rollout(self, end, checkpoint_frames=8):
        """Positions for frames 0..end; frame 0 is the observed initial surface."""
        prepared = self.prepare()

        def segment(x, targets, *prepared):
            states = []
            for target in targets:
                x = self.step(x, target, prepared)
                states.append(x)
            return torch.stack(states)

        x = self.x0
        pieces = [x[None]]
        for start in range(1, end + 1, checkpoint_frames):
            targets = self.targets[start : min(start + checkpoint_frames, end + 1)]
            if torch.is_grad_enabled():
                states = checkpoint(segment, x, targets, *prepared, use_reentrant=False)
            else:
                states = segment(x, targets, *prepared)
            pieces.append(states)
            x = states[-1]
        return torch.cat(pieces)
