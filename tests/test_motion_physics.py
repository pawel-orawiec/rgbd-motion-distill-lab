"""Closed-form analytic tests of the rolling-shutter + tau_dc conveyor physics (spec R0 Part B)."""

from __future__ import annotations

import math

import pytest
import torch

from rgbd_lab.physics import (
    Camera,
    MotionParams,
    add_stereo_depth_noise,
    belt_dir_from_yaw,
    belt_dir_on_plane,
    compensate_rgb_points,
    forward_rs_project,
    perturb_params,
    rgb_row_time,
    stereo_depth_sigma_mm,
    synthesize_rolling_shutter,
    unwarp_to_depth_time,
)

DT = torch.float64
CAM = Camera(fx=1075.65, fy=1073.90, cx=374.07, cy=255.72, width=720, height=540)
Z = 500.0  # mm
V = 200.0  # mm/s
TAU = 0.0167  # s
TRO = 0.025  # s


def plane_points(
    z: float = Z, x0: float = -40, x1: float = 30, y0: float = -25, y1: float = 35
) -> torch.Tensor:
    xs = torch.linspace(x0, x1, 71, dtype=DT)
    ys = torch.linspace(y0, y1, 61, dtype=DT)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy, torch.full_like(xx, z)], dim=-1).reshape(-1, 3)


def closed_form_rs(points: torch.Tensor, p: MotionParams) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact RGB pixel of depth-time points on a fronto-parallel belt (belt_dir z = 0)."""
    bx, by, bz = p.belt_dir
    assert bz == 0.0
    x, y, z = points.unbind(-1)
    h1 = CAM.height - 1
    num = CAM.cy + CAM.fy * (y + p.speed_mm_s * by * (p.tau_dc_s - 0.5 * p.t_ro_s)) / z
    den = 1.0 - CAM.fy * p.speed_mm_s * by * p.t_ro_s / (z * h1)
    v = num / den
    t = p.tau_dc_s + (v / h1 - 0.5) * p.t_ro_s
    u = CAM.cx + CAM.fx * (x + p.speed_mm_s * bx * t) / z
    return u, v


def test_row_time_endpoints() -> None:
    rows = torch.tensor([0.0, (CAM.height - 1) / 2, CAM.height - 1.0], dtype=DT)
    t = rgb_row_time(rows, CAM.height, TAU, TRO)
    assert torch.allclose(t, torch.tensor([TAU - TRO / 2, TAU, TAU + TRO / 2], dtype=DT))


@pytest.mark.parametrize("yaw", [0.0, 10.0, -35.0, 90.0])
def test_forward_projection_matches_closed_form(yaw: float) -> None:
    p = MotionParams(V, belt_dir_from_yaw(yaw), TAU, TRO)
    pts = plane_points()
    u, v, _ = forward_rs_project(pts, CAM, p)
    u_ref, v_ref = closed_form_rs(pts, p)
    assert float((u - u_ref).abs().max()) < 1e-5
    assert float((v - v_ref).abs().max()) < 1e-5


def test_pixel_shift_and_slant_closed_form() -> None:
    """Delta-u = fx * v * t_c(r) / Z and the rolling-shutter slant du/dr = fx v T_ro / (Z (H-1))."""
    p = MotionParams(V, (1.0, 0.0, 0.0), TAU, TRO)
    pts = plane_points()
    u0, v0 = CAM.project(pts)
    u, v, t = forward_rs_project(pts, CAM, p)
    assert float((v - v0).abs().max()) < 1e-9  # belt along +u does not move rows
    du_expected = CAM.fx * V * rgb_row_time(v0, CAM.height, TAU, TRO) / Z
    assert float((u - u0 - du_expected).abs().max()) < 1e-5
    # Vertical line of points: slope of u' over v' is the closed-form slant.
    line = torch.stack(
        [torch.zeros(50, dtype=DT), torch.linspace(-60, 60, 50, dtype=DT), torch.full((50,), Z)],
        -1,
    )
    lu, lv, _ = forward_rs_project(line, CAM, p)
    slope = (lu[1:] - lu[:-1]) / (lv[1:] - lv[:-1])
    expected = CAM.fx * V * TRO / (Z * (CAM.height - 1))
    assert float((slope - expected).abs().max()) < 1e-9
    # Sanity of magnitude at the image centre: ~3.34 mm -> ~7.2 px at 0.5 m.
    centre = forward_rs_project(torch.tensor([[0.0, 0.0, Z]], dtype=DT), CAM, p)
    assert math.isclose(float(centre[2][0]), TAU + (CAM.cy / (CAM.height - 1) - 0.5) * TRO)


@pytest.mark.parametrize("yaw", [0.0, 25.0])
def test_uncompensated_centroid_error_is_v_times_tc_of_centroid_row(yaw: float) -> None:
    """Fusing RGB-time pixels with (planar) depth shifts the 3D centroid by vel * t_c(r_c)."""
    p = MotionParams(V, belt_dir_from_yaw(yaw), TAU, TRO)
    pts = plane_points()
    u, v, _ = forward_rs_project(pts, CAM, p)
    fused = CAM.backproject(u, v, torch.full_like(u, Z))  # uncompensated: depth lookup at (u', v')
    err = fused.mean(0) - pts.mean(0)
    vel = p.velocity(dtype=DT)
    expected = vel * rgb_row_time(v.mean(), CAM.height, TAU, TRO)
    assert float((err - expected).abs().max()) < 1e-4  # mm
    assert 3.0 < float(torch.linalg.vector_norm(err)) < 4.5  # > 3 mm budget at 0.2 m/s


def test_per_row_compensation_recovers_centroid_exactly() -> None:
    p = MotionParams(V, belt_dir_from_yaw(15.0), TAU, TRO)
    pts = plane_points()
    u, v, _ = forward_rs_project(pts, CAM, p)
    rec = compensate_rgb_points(u, v, torch.full_like(u, Z), CAM, p, mode="per_row")
    assert float((rec.mean(0) - pts.mean(0)).abs().max()) < 1e-3
    assert float((rec - pts).abs().max()) < 1e-6


def test_frame_level_compensation_leaves_rolling_shutter_residual() -> None:
    p = MotionParams(V, (1.0, 0.0, 0.0), TAU, TRO)
    pts = plane_points()
    u, v, _ = forward_rs_project(pts, CAM, p)
    rec = compensate_rgb_points(u, v, torch.full_like(u, Z), CAM, p, mode="frame")
    resid = rec - pts
    expected_x = V * (v / (CAM.height - 1) - 0.5) * TRO
    assert float((resid[:, 0] - expected_x).abs().max()) < 1e-6
    assert float(resid[:, 1:].abs().max()) < 1e-9


def test_timing_residual_error_is_predictable() -> None:
    """Compensating with tau + delta leaves exactly -vel * delta (calibration residual)."""
    p = MotionParams(V, (1.0, 0.0, 0.0), TAU, TRO)
    delta = 0.001
    est = MotionParams(V, (1.0, 0.0, 0.0), TAU + delta, TRO)
    pts = plane_points()
    u, v, _ = forward_rs_project(pts, CAM, p)
    rec = compensate_rgb_points(u, v, torch.full_like(u, Z), CAM, est, mode="per_row")
    err = rec.mean(0) - pts.mean(0)
    assert float((err - torch.tensor([-V * delta, 0.0, 0.0], dtype=DT)).abs().max()) < 1e-4


def test_tilted_belt_fixed_point_is_consistent() -> None:
    """With a belt component along the optical axis the solution satisfies the row equation."""
    n = (0.0, -math.sin(math.radians(30)), -math.cos(math.radians(30)))
    p = MotionParams(250.0, belt_dir_on_plane(n, (1.0, 0.3, 0.0)), 0.0333, 0.03)
    pts = plane_points(z=600.0)
    u, v, t = forward_rs_project(pts, CAM, p)
    vel = p.velocity(dtype=DT)
    u2, v2 = CAM.project(pts + vel * rgb_row_time(v, CAM.height, p.tau_dc_s, p.t_ro_s)[:, None])
    assert float((u - u2).abs().max()) < 1e-8 and float((v - v2).abs().max()) < 1e-8
    rec = compensate_rgb_points(u, v, (pts + vel * t[:, None])[:, 2], CAM, p)
    assert float((rec - pts).abs().max()) < 1e-6


def test_zero_speed_is_identity() -> None:
    p = MotionParams(0.0, (1.0, 0.0, 0.0), TAU, TRO, t_exp_s=0.005)
    depth = torch.full((CAM.height, CAM.width), Z, dtype=DT)
    img = torch.rand(3, CAM.height, CAM.width, dtype=DT, generator=torch.Generator().manual_seed(0))
    out = synthesize_rolling_shutter(img, depth, CAM, p)
    assert float((out - img).abs().max()) < 1e-9
    back = unwarp_to_depth_time(img, depth, CAM, p)
    assert float((back - img).abs().max()) < 1e-9


def _box_scene() -> tuple[torch.Tensor, torch.Tensor]:
    """Plane at 500 mm with a 50 mm tall box (top at 450 mm) and a flat sticker on the belt."""
    depth = torch.full((CAM.height, CAM.width), Z, dtype=DT)
    box = torch.zeros(CAM.height, CAM.width, dtype=torch.bool)
    box[180:300, 250:400] = True
    depth[box] = 450.0
    return depth, box


def _centroid_px(mask: torch.Tensor) -> torch.Tensor:
    v, u = torch.nonzero(mask, as_tuple=True)
    return torch.stack([u.to(DT).mean(), v.to(DT).mean()])


def _centroid_3d(mask: torch.Tensor, z: float) -> torch.Tensor:
    c = _centroid_px(mask)
    return CAM.backproject(c[0], c[1], torch.tensor(z, dtype=DT))


def test_raster_mask_warp_matches_point_physics() -> None:
    """Rasterised RS mask of a box moves like the point-level prediction (depth-aware shift)."""
    depth, box = _box_scene()
    p = MotionParams(V, (1.0, 0.0, 0.0), TAU, TRO)
    rs_mask = synthesize_rolling_shutter(box.to(DT), depth, CAM, p, nearest=True) > 0.5
    v_idx, u_idx = torch.nonzero(box, as_tuple=True)
    pts = CAM.backproject(u_idx.to(DT), v_idx.to(DT), torch.full_like(u_idx, 450.0, dtype=DT))
    u, v, _ = forward_rs_project(pts, CAM, p)
    pred = torch.stack([u.mean(), v.mean()])
    assert float((_centroid_px(rs_mask) - pred).abs().max()) < 0.15  # px (nearest-raster rounding)
    # The box top (450 mm) shifts more pixels than the belt plane would (500 mm).
    shift_box = float(_centroid_px(rs_mask)[0] - _centroid_px(box)[0])
    assert shift_box > CAM.fx * V * TAU / Z


def test_raster_compensation_recovers_mask_and_3d_centroid() -> None:
    depth, box = _box_scene()
    p = MotionParams(V, belt_dir_from_yaw(20.0), TAU, TRO)
    rs_mask = synthesize_rolling_shutter(box.to(DT), depth, CAM, p, nearest=True)
    back = unwarp_to_depth_time(rs_mask, depth, CAM, p, nearest=True) > 0.5
    iou = float((back & box).sum() / (back | box).sum())
    assert iou > 0.99
    c_true = _centroid_3d(box, 450.0)
    c_back = _centroid_3d(back, 450.0)
    # Two nearest-neighbour mask resamplings quantise edges by <= 0.5 px each (~0.2 mm at
    # 450 mm); exact point-level recovery is verified in the closed-form tests above.
    assert float(torch.linalg.vector_norm(c_back - c_true)) < 0.25  # mm
    # Uncompensated mask is off by roughly v * t_c (> 3 mm at 0.2 m/s with tau = 16.7 ms).
    c_raw = _centroid_3d(rs_mask > 0.5, 450.0)
    assert float(torch.linalg.vector_norm(c_raw - c_true)) > 3.0


def test_image_unwarp_roundtrip_on_smooth_texture() -> None:
    depth, _ = _box_scene()
    u, v = CAM.pixel_grid(dtype=DT, device=torch.device("cpu"))
    tex = 0.5 + 0.25 * torch.sin(2 * math.pi * u / 97) * torch.cos(2 * math.pi * v / 71)
    img = tex[None].repeat(3, 1, 1)
    p = MotionParams(V, (1.0, 0.0, 0.0), TAU, TRO)
    moving = synthesize_rolling_shutter(img, depth, CAM, p)
    back = unwarp_to_depth_time(moving, depth, CAM, p)
    interior = (slice(None), slice(20, -20), slice(30, -30))
    # Exclude the box boundary band (occlusion / disocclusion changes are not invertible).
    band = torch.zeros(CAM.height, CAM.width, dtype=torch.bool)
    band[165:315, 230:425] = True
    band[195:285, 270:380] = False
    keep = ~band[20:-20, 30:-30]
    err_comp = (back[interior] - img[interior]).abs()[:, keep].max()
    err_raw = (moving[interior] - img[interior]).abs()[:, keep].max()
    assert float(err_comp) < 1e-2
    assert float(err_raw) > 5 * float(err_comp)


def test_exposure_blur_width_and_constant_preservation() -> None:
    depth = torch.full((CAM.height, CAM.width), Z, dtype=DT)
    p = MotionParams(250.0, (1.0, 0.0, 0.0), 0.0, 0.0, t_exp_s=0.010)
    const = torch.full((1, CAM.height, CAM.width), 0.7, dtype=DT)
    out = synthesize_rolling_shutter(const, depth, CAM, p)
    assert float((out[:, :, 20:-20] - 0.7).abs().max()) < 1e-9
    u, _ = CAM.pixel_grid(dtype=DT, device=torch.device("cpu"))
    step = (u >= 360).to(DT)[None]
    blurred = synthesize_rolling_shutter(step, depth, CAM, p)[0, 270]
    blur_px = CAM.fx * 250.0 * 0.010 / Z  # ~5.4 px
    rise = float(((blurred > 0.1) & (blurred < 0.9)).sum())
    # Box exposure of a step = linear ramp of width blur_px; bilinear resampling adds <= 1 px.
    assert 0.8 * blur_px - 1.0 <= rise <= 0.8 * blur_px + 2.0


def test_depth_noise_model_and_determinism() -> None:
    d = torch.tensor([500.0, 1000.0], dtype=DT)
    s = stereo_depth_sigma_mm(d, focal_px=1000.0, baseline_mm=50.0, sigma_disp_px=0.1)
    assert torch.allclose(s, torch.tensor([0.5, 2.0], dtype=DT))
    depth, _ = _box_scene()
    depth[0, 0] = 0.0
    kw = dict(focal_px=1000.0, baseline_mm=50.0, sigma_disp_px=0.1, edge_jump_mm=10.0)
    a = add_stereo_depth_noise(
        depth, **kw, edge_dropout_p=0.5, generator=torch.Generator().manual_seed(7)
    )
    b = add_stereo_depth_noise(
        depth, **kw, edge_dropout_p=0.5, generator=torch.Generator().manual_seed(7)
    )
    assert torch.equal(a, b)
    assert float(a[0, 0]) == 0.0
    dropped = (a == 0) & (depth > 0)
    assert int(dropped.sum()) > 0
    rows, cols = torch.nonzero(dropped, as_tuple=True)
    on_edge = ((rows - 179).abs() <= 1) | ((rows - 300).abs() <= 1)
    on_edge |= ((cols - 249).abs() <= 1) | ((cols - 400).abs() <= 1)
    on_edge |= (rows <= 1) & (cols <= 1)  # neighbours of the invalid corner pixel
    assert bool(on_edge.all())
    flat = depth[400:, :]
    noise = (a[400:, :] - flat).std()
    assert abs(float(noise) - 0.5) < 0.02


def test_perturb_params_is_seeded() -> None:
    p = MotionParams(V, (1.0, 0.0, 0.0), TAU, TRO)
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    a = perturb_params(p, sigma_tau_s=0.001, generator=g1)
    b = perturb_params(p, sigma_tau_s=0.001, generator=g2)
    assert a == b and a.tau_dc_s != p.tau_dc_s and a.t_ro_s == p.t_ro_s
