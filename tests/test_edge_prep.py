"""Fused R3 pre-processing reference against the R1/R2 code it replaces (CPU only)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig
from rgbd_lab.distill.height import encode_height_u8, height_above_plane
from rgbd_lab.edge.prep import fused_prep, normalise, rs_rows
from rgbd_lab.physics.camera import Camera
from rgbd_lab.physics.motion import MotionParams, forward_rs_project
from rgbd_lab.stress.replay import fuse_rgb

CAM = Camera(fx=120.0, fy=120.0, cx=39.5, cy=29.5, width=80, height=60)


def _scene(seed: int = 0) -> tuple[np.ndarray, torch.Tensor]:
    g = np.random.default_rng(seed)
    v, u = np.mgrid[0 : CAM.height, 0 : CAM.width].astype(np.float32)
    depth = 500.0 + 0.04 * (u - CAM.cx) - 0.03 * (v - CAM.cy)  # tilted belt
    depth[15:30, 20:40] -= 35.0  # a part
    depth[35:50, 50:70] -= 12.0  # a flat part
    depth[g.random(depth.shape) < 0.03] = 0.0  # dropout
    rgb = g.integers(0, 256, (CAM.height, CAM.width, 3), dtype=np.uint8)
    return rgb, torch.from_numpy(depth)


PARAMS = MotionParams(speed_mm_s=250.0, tau_dc_s=1 / 30, t_ro_s=0.025)


def test_rows_match_reference_projection() -> None:
    _, depth = _scene()
    pts = CAM.backproject_depth(torch.where(depth > 0, depth, 500.0))
    u, v = rs_rows(pts, CAM, PARAMS)
    ur, vr, _ = forward_rs_project(pts, CAM, PARAMS, mode="per_row")
    assert float((u - ur).abs().max()) < 1e-4 and float((v - vr).abs().max()) < 1e-4


@pytest.mark.parametrize("params", [PARAMS, MotionParams(100.0, tau_dc_s=1 / 60, t_ro_s=0.02)])
def test_fused_matches_r2_input(params: MotionParams) -> None:
    rgb, depth = _scene(1)
    height, valid, plane = height_above_plane(depth, CAM, DepthBaselineConfig())
    out = fused_prep(torch.from_numpy(rgb), depth, CAM, plane, params).numpy()
    ref_rgb = fuse_rgb(
        rgb, depth.numpy(), CAM, mode="per_row", estimated=params, true_params=params
    )
    ref_h = encode_height_u8(height, valid)
    diff = np.abs(out[:3].transpose(1, 2, 0).astype(int) - ref_rgb.astype(int))
    assert diff.max() <= 1 and (diff > 0).mean() < 1e-3  # only uint8 rounding ties
    assert np.array_equal(out[3], ref_h)
    assert not np.array_equal(out[:3].transpose(1, 2, 0), rgb)  # correction did move pixels


def test_static_passes_rgb_through() -> None:
    rgb, depth = _scene(2)
    _, _, plane = height_above_plane(depth, CAM, DepthBaselineConfig())
    for p in (None, MotionParams(0.0)):
        out = fused_prep(torch.from_numpy(rgb), depth, CAM, plane, p).numpy()
        assert np.array_equal(out[:3].transpose(1, 2, 0), rgb)


def test_normalise() -> None:
    x = torch.full((4, 2, 2), 255, dtype=torch.uint8)
    y = normalise(x, (0.5,) * 4, (0.25,) * 4)
    assert torch.allclose(y, torch.full_like(y, 2.0))


def test_robust_centroids_match_evaluator() -> None:
    from rgbd_lab.edge.prep import robust_centroids
    from rgbd_lab.eval.centroid import robust_centroid_mm

    _, depth = _scene(5)
    d = depth.numpy().copy()
    d[16, 21] = 900.0  # flying pixel inside the part: rejected by the MAD filter
    masks = np.zeros((3, CAM.height, CAM.width), bool)
    masks[0, 15:30, 20:40] = True
    masks[1, 35:50, 50:70] = True
    masks[2, 0:2, 0:3] = True  # too few points -> NaN
    got = robust_centroids(torch.from_numpy(masks), torch.from_numpy(d), CAM).numpy()
    k = (CAM.fx, CAM.fy, CAM.cx, CAM.cy)
    for i in range(3):
        ref = robust_centroid_mm(masks[i], d, k)
        if np.isnan(ref).all():
            assert np.isnan(got[i]).all()
        else:
            assert np.abs(got[i] - ref).max() < 0.05


def _dense_centroids(masks: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """The first, full-image ``nanmedian`` form of ``robust_centroids`` (R3 val run 1)."""
    sel = masks.bool() & (depth > 0)[None]
    z = torch.where(sel, depth[None], torch.full_like(depth[None], float("nan"))).flatten(1)
    med = torch.nanmedian(z, dim=1).values
    mad = 1.4826 * torch.nanmedian((z - med[:, None]).abs(), dim=1).values
    cut = torch.clamp(3.0 * mad, min=2.0)
    keep = sel.flatten(1) & ((z - med[:, None]).abs() <= cut[:, None])
    cnt = keep.sum(1)
    u, v = CAM.pixel_grid(dtype=torch.float32, device=depth.device)
    zz = torch.where(keep, z, torch.zeros_like(z))
    x = ((u.flatten() - CAM.cx) / CAM.fx)[None] * zz
    y = ((v.flatten() - CAM.cy) / CAM.fy)[None] * zz
    den = cnt.clamp(min=1).to(torch.float32)
    out = torch.stack([x.sum(1) / den, y.sum(1) / den, zz.sum(1) / den], dim=1)
    return torch.where((cnt >= 20)[:, None], out, torch.full_like(out, float("nan")))


def test_robust_centroids_equal_dense_form() -> None:
    from rgbd_lab.edge.prep import robust_centroids

    _, depth = _scene(7)
    d = depth.clone().to(torch.float32)
    d[17, 22] = 950.0
    d[40:43, 55:58] = 0.0  # holes inside a mask
    masks = torch.zeros((5, CAM.height, CAM.width), dtype=torch.bool)
    masks[0, 15:30, 20:40] = True  # even count
    masks[1, 35:50, 50:69] = True  # odd count
    masks[2, 0:2, 0:3] = True  # too few points
    masks[4, 10:20, 10:20] = True  # mask 3 stays empty
    got = robust_centroids(masks, d, CAM)
    ref = _dense_centroids(masks, d)
    assert torch.equal(torch.isnan(got), torch.isnan(ref))
    ok = ~torch.isnan(ref)
    assert (got[ok] - ref[ok]).abs().max() < 1e-3
    empty = robust_centroids(masks, torch.zeros_like(d), CAM)
    assert empty.shape == (5, 3) and torch.isnan(empty).all()
    assert robust_centroids(masks[:0], d, CAM).shape == (0, 3)


def test_kernel_parity_rules() -> None:
    from rgbd_lab.edge.prep import VENDOR_MEANS, VENDOR_STDS, kernel_parity

    ref = torch.tensor([10.2, 10.4996, 20.5, 30.7]).reshape(1, 1, 4).repeat(4, 1, 1)
    near = ref + torch.tensor([0.0, 0.0006, 0.0, 0.0]).reshape(1, 1, 4)  # crosses 10.5
    u8 = near.round().to(torch.uint8)
    rep = kernel_parity(u8, near, ref, VENDOR_MEANS, VENDOR_STDS)
    assert rep["passes"] and rep["u8_frac_differing_per_channel"] == [0.25] * 4
    far = ref + 0.4  # float error far above 1e-3 normalised
    rep = kernel_parity(far.round().to(torch.uint8), far, ref, VENDOR_MEANS, VENDOR_STDS)
    assert not rep["passes"]
    bad_round = u8.clone()
    bad_round[0, 0, 0] += 1  # uint8 not the kernel's own rounding
    rep = kernel_parity(bad_round, near, ref, VENDOR_MEANS, VENDOR_STDS)
    assert not rep["passes"] and not rep["kernel_rounding_consistent"]
