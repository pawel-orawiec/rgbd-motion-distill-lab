"""Pinhole camera model (OpenCV convention: x right, y down, z forward; lengths in mm)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Camera:
    """Pinhole intrinsics. Pixel ``(u, v)`` has its centre at integer coordinates."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_k(cls, k: Sequence[float], width: int, height: int) -> Camera:
        """Build from a row-major 3x3 intrinsic matrix (9 values, BOP ``cam_K``)."""
        return cls(float(k[0]), float(k[4]), float(k[2]), float(k[5]), int(width), int(height))

    def project(self, points: Tensor) -> tuple[Tensor, Tensor]:
        """Project camera-frame points ``(..., 3)`` to pixel coordinates ``(u, v)``."""
        x, y, z = points.unbind(-1)
        return self.fx * x / z + self.cx, self.fy * y / z + self.cy

    def backproject(self, u: Tensor, v: Tensor, z: Tensor) -> Tensor:
        """Back-project pixel coordinates with metric depth ``z`` to points ``(..., 3)``."""
        x = (u - self.cx) / self.fx * z
        y = (v - self.cy) / self.fy * z
        return torch.stack([x, y, z], dim=-1)

    def pixel_grid(self, *, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
        """Integer pixel-centre grids ``(u, v)`` of shape ``(H, W)``."""
        v, u = torch.meshgrid(
            torch.arange(self.height, dtype=dtype, device=device),
            torch.arange(self.width, dtype=dtype, device=device),
            indexing="ij",
        )
        return u, v

    def backproject_depth(self, depth_mm: Tensor) -> Tensor:
        """Back-project a depth map ``(H, W)`` in mm to a point map ``(H, W, 3)``."""
        u, v = self.pixel_grid(dtype=depth_mm.dtype, device=depth_mm.device)
        return self.backproject(u, v, depth_mm)
