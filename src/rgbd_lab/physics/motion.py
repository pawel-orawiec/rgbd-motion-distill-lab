"""Global-shutter depth vs. rolling-shutter RGB over a moving conveyor.

Timing model (seconds, depth frame captured instantaneously at ``t_d = 0``)::

    t_c(r) = tau_dc + (r / (H - 1) - 0.5) * T_ro

``r`` is the continuous RGB row coordinate (pixel centres at integers). Everything on the belt
translates rigidly with velocity ``speed * belt_dir`` (mm/s, camera frame), so a point at
depth-time position ``P`` is at ``P + vel * t`` at time ``t``.

Three operations are provided, all depth-aware and exact for points (images are resampled):

* :func:`forward_rs_project` — where a depth-time 3D point appears in the rolling-shutter RGB
  image (solves the implicit row equation by fixed-point iteration).
* :func:`synthesize_rolling_shutter` — render the RGB image (or a mask) a rolling-shutter
  camera records while the belt moves, including exposure motion blur.
* :func:`unwarp_to_depth_time` — compensation: resample a rolling-shutter RGB image (or mask)
  onto the depth-time pixel grid using the global-shutter depth, with ``none``, ``frame``
  (``tau_dc`` only) or ``per_row`` (``tau_dc`` + ``T_ro``) timing models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from rgbd_lab.physics.camera import Camera

CompensationMode = Literal["none", "frame", "per_row"]


@dataclass(frozen=True)
class MotionParams:
    """Belt motion and sensor timing. Lengths in mm, times in seconds."""

    speed_mm_s: float
    belt_dir: tuple[float, float, float] = (1.0, 0.0, 0.0)
    tau_dc_s: float = 0.0
    t_ro_s: float = 0.0
    t_exp_s: float = 0.0

    def velocity(self, *, dtype: torch.dtype, device: torch.device | None = None) -> Tensor:
        d = torch.tensor(self.belt_dir, dtype=dtype, device=device)
        out: Tensor = self.speed_mm_s * d / torch.linalg.vector_norm(d)
        return out


def belt_dir_from_yaw(yaw_deg: float) -> tuple[float, float, float]:
    """Belt direction in the image plane of a top-down camera, ``yaw`` from image ``+u``."""
    a = math.radians(yaw_deg)
    return (math.cos(a), math.sin(a), 0.0)


def belt_dir_on_plane(
    plane_normal: tuple[float, float, float], reference: tuple[float, float, float] = (1, 0, 0)
) -> tuple[float, float, float]:
    """Unit belt direction lying in a (tilted) support plane, closest to ``reference``."""
    n = torch.tensor(plane_normal, dtype=torch.float64)
    n = n / torch.linalg.vector_norm(n)
    r = torch.tensor(reference, dtype=torch.float64)
    d = r - (r @ n) * n
    d = d / torch.linalg.vector_norm(d)
    return (float(d[0]), float(d[1]), float(d[2]))


def rgb_row_time(rows: Tensor, height: int, tau_dc_s: float, t_ro_s: float) -> Tensor:
    """Capture time ``t_c(r)`` of RGB row coordinate(s) ``rows`` (continuous)."""
    return tau_dc_s + (rows / (height - 1) - 0.5) * t_ro_s


def _times_for_rows(rows: Tensor, cam: Camera, p: MotionParams, mode: CompensationMode) -> Tensor:
    if mode == "none":
        return torch.zeros_like(rows)
    if mode == "frame":
        return torch.full_like(rows, p.tau_dc_s)
    return rgb_row_time(rows, cam.height, p.tau_dc_s, p.t_ro_s)


def forward_rs_project(
    points: Tensor,
    cam: Camera,
    params: MotionParams,
    *,
    mode: CompensationMode = "per_row",
    time_offset_s: float = 0.0,
    max_iter: int = 50,
    tol_px: float = 1e-10,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pixel ``(u', v')`` and capture time where depth-time points ``(..., 3)`` appear in RGB.

    ``mode`` selects the timing model used: ``per_row`` is the true rolling-shutter physics,
    ``frame`` assumes every row is captured at ``tau_dc`` and ``none`` assumes ``t = 0``.
    ``time_offset_s`` shifts the capture time (used for sub-exposure samples).
    The row equation ``v' = proj_v(P + vel * t_c(v'))`` is a contraction for any physical
    speed, so plain fixed-point iteration converges to machine precision in a few steps.
    """
    vel = params.velocity(dtype=points.dtype, device=points.device)
    u, v = cam.project(points)
    t = _times_for_rows(v, cam, params, mode) + time_offset_s
    for _ in range(max_iter):
        u, v_new = cam.project(points + vel * t[..., None])
        t_new = _times_for_rows(v_new, cam, params, mode) + time_offset_s
        done = bool(torch.max(torch.abs(v_new - v)) <= tol_px) if v.numel() else True
        v, t = v_new, t_new
        if done or mode != "per_row":
            break
    u, v = cam.project(points + vel * t[..., None])
    return u, v, t


def compensate_rgb_points(
    u_rgb: Tensor,
    v_rgb: Tensor,
    z_rgb_time: Tensor,
    cam: Camera,
    params: MotionParams,
    *,
    mode: CompensationMode = "per_row",
) -> Tensor:
    """Map RGB observations back to depth-time 3D points (point-level inverse).

    ``z_rgb_time`` is the depth of the observed point at its RGB capture time. The capture
    time is known from the row, so the inverse is explicit: ``P = backproject(u', v', z) -
    vel * t_c(v')`` (``mode`` selects the timing model, as in :func:`forward_rs_project`).
    """
    vel = params.velocity(dtype=u_rgb.dtype, device=u_rgb.device)
    t = _times_for_rows(v_rgb, cam, params, mode)
    return cam.backproject(u_rgb, v_rgb, z_rgb_time) - vel * t[..., None]


def _to_grid(u: Tensor, v: Tensor, cam: Camera) -> Tensor:
    gx = 2.0 * u / (cam.width - 1) - 1.0
    gy = 2.0 * v / (cam.height - 1) - 1.0
    return torch.stack([gx, gy], dim=-1)[None]


def sample_image(
    img: Tensor, u: Tensor, v: Tensor, cam: Camera, *, mode: str = "bilinear"
) -> Tensor:
    """Sample ``img`` (``(H, W)`` or ``(C, H, W)``) at continuous pixel coords ``(u, v)``.

    Out-of-image samples return 0. ``mode`` is ``bilinear`` or ``nearest``.
    """
    squeeze = img.dim() == 2
    x = img[None, None] if squeeze else img[None]
    grid = _to_grid(u, v, cam).to(x.dtype)
    out = F.grid_sample(x, grid, mode=mode, padding_mode="zeros", align_corners=True)[0]
    return out[0] if squeeze else out


def _fill_invalid_depth(depth_mm: Tensor) -> Tensor:
    valid = depth_mm > 0
    if bool(valid.all()):
        return depth_mm
    fill = depth_mm[valid].median() if bool(valid.any()) else depth_mm.new_tensor(1000.0)
    return torch.where(valid, depth_mm, fill)


def rs_source_coords(
    depth_mm: Tensor,
    cam: Camera,
    params: MotionParams,
    *,
    time_offset_s: float = 0.0,
    iters: int = 6,
) -> tuple[Tensor, Tensor]:
    """For every rolling-shutter RGB pixel, the depth-time pixel it images.

    Output pixel ``(u', v')`` is captured at ``t = t_c(v') + time_offset_s``; the scene point it
    sees sat at depth-time pixel ``(u_s, v_s)`` with ``proj(backproject(u_s, v_s, Z(u_s, v_s)) +
    vel * t) = (u', v')``. Solved by fixed-point iteration with nearest-neighbour depth lookup
    (depth is never interpolated across object boundaries). Near depth discontinuities the
    solution picks one surface; disocclusions therefore show stretched background texture, a
    documented limitation of single-layer image warping.
    """
    dtype, device = depth_mm.dtype, depth_mm.device
    depth = _fill_invalid_depth(depth_mm)
    fallback = depth.median()
    vel = params.velocity(dtype=dtype, device=device)
    u_out, v_out = cam.pixel_grid(dtype=dtype, device=device)
    t = rgb_row_time(v_out, cam.height, params.tau_dc_s, params.t_ro_s) + time_offset_s

    def solve(z_init: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # First step uses the initial depth guess, then fixed-point refinement.
        pu, pv = cam.project(cam.backproject(u_out, v_out, z_init) - vel * t[..., None])
        us, vs = pu, pv
        for _ in range(iters):
            z = sample_image(depth, us, vs, cam, mode="nearest")
            z = torch.where(z > 0, z, fallback)
            pu, pv = cam.project(cam.backproject(us, vs, z) + vel * t[..., None])
            us = us + (u_out - pu)
            vs = vs + (v_out - pv)
        z = sample_image(depth, us, vs, cam, mode="nearest")
        z = torch.where(z > 0, z, fallback)
        pu, pv = cam.project(cam.backproject(us, vs, z) + vel * t[..., None])
        resid = torch.maximum((pu - u_out).abs(), (pv - v_out).abs())
        return us, vs, z, resid

    # Candidate A: the local surface; candidate B: the nearest surface in a window as large as
    # the maximal image motion. Among self-consistent solutions the nearest surface occludes.
    z_min = float(depth.min())
    t_max = abs(params.tau_dc_s) + abs(params.t_ro_s) / 2 + abs(time_offset_s)
    max_shift = max(cam.fx, cam.fy) * params.speed_mm_s * t_max / max(z_min, 1e-6)
    radius = min(int(math.ceil(max_shift)) + 1, 64)
    if radius > 0 and params.speed_mm_s != 0:
        local_min = -F.max_pool2d(-depth[None, None], 2 * radius + 1, 1, radius)[0, 0]
    else:
        local_min = depth
    ua, va, za, ra = solve(depth)
    ub, vb, zb, rb = solve(local_min)
    ok_a, ok_b = ra < 0.5, rb < 0.5
    use_b = (ok_b & ~ok_a) | (ok_b & ok_a & (zb < za))
    return torch.where(use_b, ub, ua), torch.where(use_b, vb, va)


def exposure_offsets(
    cam: Camera, params: MotionParams, depth_mm: Tensor, *, max_step_px: float = 0.5
) -> list[float]:
    """Sub-exposure time offsets (centred on ``t_c``) fine enough for smooth blur."""
    if params.t_exp_s <= 0 or params.speed_mm_s == 0:
        return [0.0]
    valid = depth_mm[depth_mm > 0]
    z_min = float(valid.min()) if valid.numel() else 500.0
    blur_px = max(cam.fx, cam.fy) * params.speed_mm_s * params.t_exp_s / z_min
    n = max(2, math.ceil(blur_px / max_step_px) + 1)
    return [params.t_exp_s * (i / (n - 1) - 0.5) for i in range(n)]


def synthesize_rolling_shutter(
    img: Tensor,
    depth_mm: Tensor,
    cam: Camera,
    params: MotionParams,
    *,
    nearest: bool = False,
    iters: int = 6,
    blur_max_step_px: float = 0.5,
) -> Tensor:
    """Render what a rolling-shutter camera records of the moving scene (with exposure blur).

    ``img`` is the static depth-time-aligned image ``(C, H, W)`` (float) or a mask ``(H, W)``.
    With ``nearest=True`` (masks) no blur is applied and the mask is sampled at the mid-exposure
    time; otherwise the image is averaged over sub-exposure samples (box exposure profile).
    """
    if nearest:
        us, vs = rs_source_coords(depth_mm, cam, params, iters=iters)
        return sample_image(img, us, vs, cam, mode="nearest")
    acc = torch.zeros_like(img)
    offsets = exposure_offsets(cam, params, depth_mm, max_step_px=blur_max_step_px)
    for off in offsets:
        us, vs = rs_source_coords(depth_mm, cam, params, time_offset_s=off, iters=iters)
        acc = acc + sample_image(img, us, vs, cam, mode="bilinear")
    return acc / len(offsets)


def unwarp_to_depth_time(
    rgb_moving: Tensor,
    depth_mm: Tensor,
    cam: Camera,
    params: MotionParams,
    *,
    mode: CompensationMode = "per_row",
    nearest: bool = False,
) -> Tensor:
    """Compensation: resample a rolling-shutter image onto the depth-time pixel grid.

    For each depth pixel, the global-shutter depth gives the depth-time 3D point, whose RGB
    location follows from :func:`forward_rs_project` under the chosen timing model. ``params``
    are the *estimated* calibration (use :func:`perturb_params` to inject residual errors).
    Pixels with invalid depth use the median scene depth (support-plane approximation).
    """
    if mode == "none":
        return rgb_moving
    depth = _fill_invalid_depth(depth_mm)
    points = cam.backproject_depth(depth)
    u, v, _ = forward_rs_project(points, cam, params, mode=mode)
    return sample_image(rgb_moving, u, v, cam, mode="nearest" if nearest else "bilinear")


def perturb_params(
    params: MotionParams,
    *,
    sigma_tau_s: float = 0.0,
    sigma_t_ro_s: float = 0.0,
    sigma_speed_rel: float = 0.0,
    generator: torch.Generator | None = None,
) -> MotionParams:
    """Draw an *estimated* calibration around the true one (Gaussian residuals)."""
    z = torch.randn(3, generator=generator, dtype=torch.float64)
    return replace(
        params,
        tau_dc_s=params.tau_dc_s + sigma_tau_s * float(z[0]),
        t_ro_s=params.t_ro_s + sigma_t_ro_s * float(z[1]),
        speed_mm_s=params.speed_mm_s * (1.0 + sigma_speed_rel * float(z[2])),
    )


def stereo_depth_sigma_mm(
    depth_mm: Tensor, *, focal_px: float, baseline_mm: float, sigma_disp_px: float
) -> Tensor:
    """Active-stereo depth noise ``sigma_z = Z^2 * sigma_d / (f * B)`` (mm)."""
    return depth_mm**2 * sigma_disp_px / (focal_px * baseline_mm)


def add_stereo_depth_noise(
    depth_mm: Tensor,
    *,
    focal_px: float,
    baseline_mm: float,
    sigma_disp_px: float,
    edge_jump_mm: float = 0.0,
    edge_dropout_p: float = 0.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Gaussian disparity noise plus random dropout of pixels at depth discontinuities.

    Invalid pixels (``depth <= 0``) stay invalid. Dropout marks pixels as invalid (0), mimicking
    stereo matching failures / flying pixels at object edges.
    """
    valid = depth_mm > 0
    sigma = stereo_depth_sigma_mm(
        depth_mm, focal_px=focal_px, baseline_mm=baseline_mm, sigma_disp_px=sigma_disp_px
    )
    noise = torch.randn(
        depth_mm.shape, generator=generator, dtype=depth_mm.dtype, device=depth_mm.device
    )
    out = torch.where(valid, depth_mm + sigma * noise, torch.zeros_like(depth_mm))
    if edge_dropout_p > 0 and edge_jump_mm > 0:
        jump = depth_jump_map(depth_mm) > edge_jump_mm
        drop = torch.rand(
            depth_mm.shape, generator=generator, dtype=depth_mm.dtype, device=depth_mm.device
        )
        out = torch.where(jump & (drop < edge_dropout_p), torch.zeros_like(out), out)
    return out


def depth_jump_map(depth_mm: Tensor) -> Tensor:
    """Maximum absolute depth difference to the 4-neighbours (0 where depth is invalid)."""
    d = depth_mm
    pad = F.pad(d[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    diffs = torch.stack(
        [
            (pad[1:-1, 2:] - d).abs(),
            (pad[1:-1, :-2] - d).abs(),
            (pad[2:, 1:-1] - d).abs(),
            (pad[:-2, 1:-1] - d).abs(),
        ]
    )
    jump = diffs.max(dim=0).values
    return torch.where(d > 0, jump, torch.zeros_like(jump))
