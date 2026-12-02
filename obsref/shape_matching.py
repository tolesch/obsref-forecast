"""Overlapping regional shape matching (Sec. III-B1).

References
  [SM]       Mueller, Heidelberger, Teschner, Gross. Meshless Deformations Based on Shape
             Matching. ACM Trans. Graph. 2005.
  [FastLSM]  Rivers, James. FastLSM: Fast Lattice Shape Matching for Robust Real-Time
             Deformation. ACM Trans. Graph. 2007.

Each region is fitted by shape matching [SM]; goals of overlapping regions are averaged
[FastLSM]. Unlike FastLSM, regions are sparse kNN nodes with Gaussian weights, not a lattice.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree


def farthest_points(points, count, seed=0):
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(points)))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(int(count) - 1):
        j = int(np.argmax(distance))
        chosen.append(j)
        distance = np.minimum(distance, np.linalg.norm(points - points[j], axis=1))
    return np.array(chosen, dtype=np.int64)


def build_scaffold(rest, n_nodes, k, seed=0):
    """Scaffold nodes and the memberships of every point in its k nearest nodes.

    Each node defines one of the overlapping shape-matching regions [FastLSM].

    Returns (member point ids, member node ids), the node point ids and the rest
    distance of each membership.
    """
    rest = np.asarray(rest)
    nodes = farthest_points(rest, n_nodes, seed)
    distances, nearest = cKDTree(rest[nodes]).query(rest, k=int(k))

    members = np.repeat(np.arange(len(rest), dtype=np.int64), int(k))
    regions = nearest.reshape(-1).astype(np.int64)
    return (members, regions), nodes, distances.reshape(-1).astype(np.float32)


def polar_rotation(A):
    """The proper rotation closest to A (no reflections), the rotation of shape matching [SM]."""
    U, _, Vh = torch.linalg.svd(A)
    d = torch.det(U @ Vh)
    signs = torch.stack([torch.ones_like(d), torch.ones_like(d), torch.sign(d)], dim=-1)
    return U @ torch.diag_embed(signs) @ Vh
