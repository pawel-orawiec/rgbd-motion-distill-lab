"""Fused Triton pre-processing kernel against the PyTorch reference (Triton interpreter, CPU)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig
from rgbd_lab.distill.height import height_above_plane
from rgbd_lab.edge.prep import (
    VENDOR_MEANS,
    VENDOR_STDS,
    fused_prep,
    fused_prep_levels,
    kernel_parity,
)
from rgbd_lab.edge.triton_prep import fused_prep_triton
from rgbd_lab.physics.camera import Camera
from rgbd_lab.physics.motion import MotionParams, belt_dir_from_yaw

CAM = Camera(fx=120.0, fy=121.0, cx=39.3, cy=29.6, width=80, height=60)


def _scene(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = np.random.default_rng(seed)
    v, u = np.mgrid[0 : CAM.height, 0 : CAM.width].astype(np.float32)
    depth = 500.0 + 0.04 * (u - CAM.cx) - 0.03 * (v - CAM.cy)
    depth[15:30, 20:40] -= 35.0
    depth[35:50, 50:70] -= 12.0
    depth[g.random(depth.shape) < 0.03] = 0.0
    d = torch.from_numpy(depth)
    _, _, plane = height_above_plane(d, CAM, DepthBaselineConfig())
    rgb = torch.from_numpy(g.integers(0, 256, (CAM.height, CAM.width, 3), dtype=np.uint8))
    return rgb, d, plane


@pytest.mark.parametrize(
    "params",
    [
        None,
        MotionParams(0.0),
        MotionParams(250.0, tau_dc_s=1 / 30, t_ro_s=0.025),
        MotionParams(150.0, belt_dir=belt_dir_from_yaw(30.0), tau_dc_s=1 / 60, t_ro_s=0.03),
    ],
)
def test_triton_matches_reference(params: MotionParams | None) -> None:
    rgb, depth, plane = _scene(3)
    ref = fused_prep(rgb, depth, CAM, plane, params).to(torch.int16)
    out = fused_prep_triton(rgb, depth, CAM, plane, params, block=256).to(torch.int16)
    diff = (out - ref).abs()
    assert int(diff.max()) <= 1  # uint8 rounding ties only (spec R3 §2)
    assert float((diff > 0).float().mean()) < 1e-3
    lv = fused_prep_triton(rgb, depth, CAM, plane, params, block=256, levels=True)
    ref_lv = fused_prep_levels(rgb, depth, CAM, plane, params)
    rep = kernel_parity(out.to(torch.uint8), lv, ref_lv, VENDOR_MEANS, VENDOR_STDS)
    assert rep["passes"], rep
    assert rep["levels_max_abs"] < 1e-2


def test_triton_rejects_wrong_shapes() -> None:
    rgb, depth, plane = _scene(4)
    with pytest.raises(ValueError):
        fused_prep_triton(rgb[:10], depth, CAM, plane, None)
