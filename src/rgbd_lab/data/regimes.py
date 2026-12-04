"""Per-object difficulty regimes, fixed before any baseline was run (spec R0 Part A).

* ``thin_or_low_height``: robust top height above the support plane (p95 of visible-surface
  heights) < 15 mm, or visible metric footprint < 600 mm^2 (few depth samples, low SNR).
* ``cluttered_touching``: the visible mask touches another annotated object's visible mask
  (2 px dilation), or the 3D gap to another annotated object is < 10 mm.
* ``isolated``: neither of the above (which implies height >= 15 mm).

Primary regime priority: thin_or_low_height > cluttered_touching > isolated. The boolean
flags are stored as well so other stratifications remain possible.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class RegimeRules:
    thin_height_mm: float = 15.0
    small_footprint_mm2: float = 600.0
    touch_dilate_px: int = 2
    touch_gap_mm: float = 10.0
    max_points_for_gap: int = 3000
    min_valid_visib_fract: float = 0.1


DEFAULT_RULES = RegimeRules()


def backproject_mask(
    mask: NDArray[np.bool_], depth_mm: NDArray[np.floating], k: NDArray[np.float64]
) -> NDArray[np.float64]:
    vv, uu = np.nonzero(mask & (depth_mm > 0))
    z = depth_mm[vv, uu].astype(np.float64)
    return np.stack([(uu - k[0, 2]) / k[0, 0] * z, (vv - k[1, 2]) / k[1, 1] * z, z], axis=1)


def _subsample(points: NDArray[np.float64], n: int, seed: int) -> NDArray[np.float64]:
    if len(points) <= n:
        return points
    idx = np.random.default_rng(seed).choice(len(points), size=n, replace=False)
    return points[idx]


def tag_objects(
    masks: Sequence[NDArray[np.bool_]],
    depth_mm: NDArray[np.floating],
    k: NDArray[np.float64],
    plane: NDArray[np.float64],
    rules: RegimeRules = DEFAULT_RULES,
) -> list[dict[str, Any]]:
    """Height, footprint, contact and gap features plus the primary regime of every object.

    ``masks`` are the visible masks of *all* annotated objects in the frame (including those
    later treated as ignore regions), so contacts with weakly visible neighbours count.
    """
    struct = np.ones((3, 3), dtype=bool)
    pts = [backproject_mask(m, depth_mm, k) for m in masks]
    dil = [binary_dilation(m, structure=struct, iterations=rules.touch_dilate_px) for m in masks]
    trees = [
        cKDTree(_subsample(p, rules.max_points_for_gap, seed=i)) if len(p) else None
        for i, p in enumerate(pts)
    ]
    out: list[dict[str, Any]] = []
    for i in range(len(masks)):
        p = pts[i]
        if len(p):
            heights = p @ plane[:3] + plane[3]
            height = float(np.percentile(heights, 95))
            pix_area = (p[:, 2] / k[0, 0]) * (p[:, 2] / k[1, 1])
            footprint = float(pix_area.sum())
        else:
            height, footprint = float("nan"), 0.0
        contact = any(j != i and bool((dil[i] & masks[j]).any()) for j in range(len(masks)))
        gap = float("inf")
        ti = trees[i]
        if ti is not None:
            for j, tj in enumerate(trees):
                if j == i or tj is None:
                    continue
                d, _ = tj.query(ti.data, k=1, distance_upper_bound=50.0)
                gap = min(gap, float(np.min(d)))
        thin = (not np.isfinite(height)) or height < rules.thin_height_mm
        thin = thin or footprint < rules.small_footprint_mm2
        touching = contact or gap < rules.touch_gap_mm
        regime = (
            "thin_or_low_height" if thin else ("cluttered_touching" if touching else "isolated")
        )
        out.append(
            {
                "height_mm": round(height, 3) if np.isfinite(height) else None,
                "footprint_mm2": round(footprint, 1),
                "contact_2d": contact,
                "min_gap_mm": round(gap, 3) if np.isfinite(gap) else None,
                "thin": bool(thin),
                "touching": bool(touching),
                "regime": regime,
            }
        )
    return out
