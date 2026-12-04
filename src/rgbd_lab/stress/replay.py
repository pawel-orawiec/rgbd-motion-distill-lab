"""Replay one frozen stress cell on a static RGB-D frame and fuse the result (Gate R1).

The static T-LESS RGB is aligned with its depth, so it is treated as the scene at depth time
``t = 0``. :func:`moving_rgb` renders what the rolling-shutter colour camera records while the
belt moves (true parameters, exposure blur). :func:`fuse_rgb` then puts that image back onto
the depth grid under one fusion mode:

* ``none``           - the moving RGB is used as if aligned with depth;
* ``frame``          - unwarped with the *estimated* ``tau_dc`` only (no per-row term);
* ``per_row``        - unwarped with the *estimated* ``tau_dc`` and ``T_ro``;
* ``oracle_per_row`` - unwarped with the *true* parameters (ceiling, reported once).

Depth (global shutter, ``t = 0``) is never changed, so GT masks and GT centroids stay exact.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray

from rgbd_lab.physics.camera import Camera
from rgbd_lab.physics.motion import (
    CompensationMode,
    MotionParams,
    synthesize_rolling_shutter,
    unwarp_to_depth_time,
)

FusionMode = Literal["none", "frame", "per_row", "oracle_per_row"]
FUSION_MODES: tuple[FusionMode, ...] = ("none", "frame", "per_row", "oracle_per_row")


def _to_chw(rgb: NDArray[np.uint8], device: torch.device | str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).float()


def _to_hwc_u8(img: torch.Tensor) -> NDArray[np.uint8]:
    out: NDArray[np.uint8] = (
        img.clamp(0, 255).round().to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
    )
    return out


def moving_rgb(
    rgb: NDArray[np.uint8],
    depth_mm: NDArray[np.floating],
    cam: Camera,
    true_params: MotionParams,
    *,
    blur_max_step_px: float = 0.5,
    device: torch.device | str = "cpu",
) -> NDArray[np.uint8]:
    """The rolling-shutter RGB frame ``(H, W, 3)`` recorded while the belt moves."""
    if true_params.speed_mm_s == 0:
        return rgb
    d = torch.from_numpy(np.asarray(depth_mm, dtype=np.float32)).to(device)
    img = synthesize_rolling_shutter(
        _to_chw(rgb, device), d, cam, true_params, blur_max_step_px=blur_max_step_px
    )
    return _to_hwc_u8(img)


def fuse_rgb(
    rgb_moving: NDArray[np.uint8],
    depth_mm: NDArray[np.floating],
    cam: Camera,
    *,
    mode: FusionMode,
    estimated: MotionParams,
    true_params: MotionParams,
    device: torch.device | str = "cpu",
    nearest: bool = False,
) -> NDArray[np.uint8]:
    """The RGB image the segmenter sees on the depth grid under ``mode``.

    ``nearest`` switches the unwarp resampling from bilinear to nearest-neighbour (used only
    for the R1 sampling-sensitivity check).
    """
    if mode == "none" or true_params.speed_mm_s == 0:
        return rgb_moving
    params = true_params if mode == "oracle_per_row" else estimated
    timing: CompensationMode = "frame" if mode == "frame" else "per_row"
    d = torch.from_numpy(np.asarray(depth_mm, dtype=np.float32)).to(device)
    img = unwarp_to_depth_time(
        _to_chw(rgb_moving, device), d, cam, params, mode=timing, nearest=nearest
    )
    return _to_hwc_u8(img)
