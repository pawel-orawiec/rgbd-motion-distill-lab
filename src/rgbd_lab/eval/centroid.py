"""Robust metric 3D centroid of an instance mask (mm, camera frame).

One estimator is used for ground truth and predictions alike, so a perfect mask has zero
centroid error and every error measures how mask (or timing) errors propagate into 3D:

1. take the mask pixels with valid depth and back-project them;
2. reject depth outliers (background bleed, flying pixels): keep points whose depth lies within
   ``max(k * 1.4826 * MAD, z_floor_mm)`` of the median depth;
3. return the mean of the kept 3D points (NaN when fewer than ``min_points`` remain).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CentroidConfig:
    mad_k: float = 3.0
    z_floor_mm: float = 2.0
    min_points: int = 20


DEFAULT_CENTROID = CentroidConfig()


def robust_centroid_mm(
    mask: NDArray[np.bool_],
    depth_mm: NDArray[np.floating],
    k: NDArray[np.floating] | tuple[float, float, float, float],
    cfg: CentroidConfig = DEFAULT_CENTROID,
) -> NDArray[np.float64]:
    """3D centroid ``(X, Y, Z)`` in mm of ``mask`` given a depth map and intrinsics.

    ``k`` is either a 3x3 matrix or ``(fx, fy, cx, cy)``.
    """
    fx, fy, cx, cy = _intrinsics(k)
    vv, uu = np.nonzero(mask & (depth_mm > 0))
    if vv.size < cfg.min_points:
        return np.full(3, np.nan)
    z = depth_mm[vv, uu].astype(np.float64)
    med = np.median(z)
    mad = 1.4826 * np.median(np.abs(z - med))
    keep = np.abs(z - med) <= max(cfg.mad_k * mad, cfg.z_floor_mm)
    if int(keep.sum()) < cfg.min_points:
        return np.full(3, np.nan)
    z = z[keep]
    x = (uu[keep] - cx) / fx * z
    y = (vv[keep] - cy) / fy * z
    return np.array([x.mean(), y.mean(), z.mean()])


def _intrinsics(
    k: NDArray[np.floating] | tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    if isinstance(k, tuple):
        return k
    a = np.asarray(k, dtype=np.float64).reshape(3, 3)
    return float(a[0, 0]), float(a[1, 1]), float(a[0, 2]), float(a[1, 2])
