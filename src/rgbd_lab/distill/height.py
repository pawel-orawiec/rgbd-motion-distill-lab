"""Height-above-support-plane channel for the RGB-D student (spec R2 §2).

The plane is fitted on the frame's own depth with the R0 depth-baseline RANSAC, exactly as the
baseline does at inference, so training and deployment compute the channel the same way.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig, fit_support_plane
from rgbd_lab.physics.camera import Camera

HEIGHT_MM_PER_LEVEL = 0.5  # uint8 step; 255 levels -> 127.5 mm


def encode_height_u8(height_mm: Tensor, valid: Tensor) -> NDArray[np.uint8]:
    """Height (mm) -> uint8 at 0.5 mm per level, clipped to [0, 127.5] mm; invalid -> 0."""
    h = torch.where(valid, height_mm, torch.zeros_like(height_mm))
    q = (h / HEIGHT_MM_PER_LEVEL).round().clamp(0, 255).to(torch.uint8)
    out: NDArray[np.uint8] = q.cpu().numpy()
    return out


def decode_height_u8(code: NDArray[np.uint8]) -> NDArray[np.float32]:
    out: NDArray[np.float32] = code.astype(np.float32) * HEIGHT_MM_PER_LEVEL
    return out


def height_above_plane(
    depth_mm: Tensor, cam: Camera, cfg: DepthBaselineConfig
) -> tuple[Tensor, Tensor, Tensor]:
    """``(height_mm (H, W), valid (H, W), plane (4,))`` from metric depth (mm, 0 = invalid)."""
    depth = depth_mm.to(torch.float32)
    valid = depth > 0
    points = cam.backproject_depth(depth)
    plane, _ = fit_support_plane(points, valid, cfg)
    height = torch.where(valid, points @ plane[:3] + plane[3], torch.zeros_like(depth))
    return height, valid, plane


def height_channel(depth_mm: Tensor, cam: Camera, cfg: DepthBaselineConfig) -> NDArray[np.uint8]:
    """The uint8 fourth channel of the student input."""
    height, valid, _ = height_above_plane(depth_mm, cam, cfg)
    return encode_height_u8(height, valid)
