"""Pinhole projection used for the image-space evaluation (Sec. IV-C, Fig. 4, 5)."""

from __future__ import annotations

import numpy as np

# fx, fy, cx, cy of the 640 x 512 reconstruction frames
INTRINSICS = np.array([577.5528, 577.5528, 326.3471, 250.33])
IMAGE_SIZE = (640, 512)


def project(x):
    with np.errstate(divide='ignore', invalid='ignore'):
        return x[..., :2] / x[..., 2, None] * INTRINSICS[:2] + INTRINSICS[2:]


def image_error(pred, target_uv, mask):
    """Mean pixel distance on the scoring mask; None if any prediction is behind the camera."""
    selected = pred[mask]
    bad = ~np.isfinite(selected).all(1) | (selected[:, 2] <= 0)
    if bad.any():
        return None, int(bad.sum())
    return float(np.linalg.norm(project(selected) - target_uv[mask], axis=1).mean()), 0
