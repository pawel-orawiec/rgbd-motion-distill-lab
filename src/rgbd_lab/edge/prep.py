"""PyTorch reference of the fused R3 pre-processing (spec R3 §2).

One pass over the depth grid produces the student's uint8 ``RGB + height`` input:

1. invalid depth is filled with the frame's median valid depth (as ``_fill_invalid_depth``);
2. each depth pixel is back-projected to its depth-time 3D point ``P``;
3. the rolling-shutter capture row is solved with a *fixed* number of fixed-point
   iterations (the Triton kernel cannot loop to a tolerance per pixel);
4. the RGB image is sampled bilinearly at ``(u', v')`` with zeros outside the image
   (``grid_sample(align_corners=True)`` semantics), then rounded to uint8;
5. the height above the support plane is encoded at 0.5 mm per level (invalid -> 0).

It is written pixel-wise, with explicit bilinear weights, so it mirrors the Triton kernel
line by line, and it is tested against the R1/R2 code it replaces
(``unwarp_to_depth_time`` + ``height_channel``).
"""

from __future__ import annotations

import torch
from torch import Tensor

from rgbd_lab.distill.height import HEIGHT_MM_PER_LEVEL
from rgbd_lab.physics.camera import Camera
from rgbd_lab.physics.motion import MotionParams

DEFAULT_ROW_ITERS = 4  # spec R3 §2: fixed iterations of the row equation


def fill_value(depth_mm: Tensor) -> Tensor:
    """Fill depth for invalid pixels: median valid depth, 1000 mm if none (R1 rule)."""
    valid = depth_mm > 0
    if bool(valid.any()):
        return depth_mm[valid].median()
    return depth_mm.new_tensor(1000.0)


def _row_time(v: Tensor, height: int, params: MotionParams) -> Tensor:
    return params.tau_dc_s + (v / (height - 1) - 0.5) * params.t_ro_s


def rs_rows(
    points: Tensor, cam: Camera, params: MotionParams, iters: int = DEFAULT_ROW_ITERS
) -> tuple[Tensor, Tensor]:
    """``(u', v')`` where depth-time points appear in the rolling-shutter RGB image."""
    vel = params.velocity(dtype=points.dtype, device=points.device)
    _, v = cam.project(points)
    t = _row_time(v, cam.height, params)
    for _ in range(iters):
        _, v = cam.project(points + vel * t[..., None])
        t = _row_time(v, cam.height, params)
    return cam.project(points + vel * t[..., None])


def bilinear_zeros(img: Tensor, u: Tensor, v: Tensor) -> Tensor:
    """Sample ``img (C, H, W)`` at pixel coords ``(u, v)``; out-of-image taps count as 0."""
    _, h, w = img.shape
    x0, y0 = torch.floor(u), torch.floor(v)
    wx, wy = u - x0, v - y0
    out = torch.zeros((img.shape[0], *u.shape), dtype=img.dtype, device=img.device)
    for dx, dy, wgt in (
        (0, 0, (1 - wx) * (1 - wy)),
        (1, 0, wx * (1 - wy)),
        (0, 1, (1 - wx) * wy),
        (1, 1, wx * wy),
    ):
        xi, yi = x0 + dx, y0 + dy
        inside = (xi >= 0) & (xi <= w - 1) & (yi >= 0) & (yi <= h - 1)
        xc = xi.clamp(0, w - 1).long()
        yc = yi.clamp(0, h - 1).long()
        tap = img[:, yc, xc]
        out = out + torch.where(inside, wgt, torch.zeros_like(wgt)) * tap
    return out


def encode_height(height_mm: Tensor, valid: Tensor) -> Tensor:
    """Height (mm) -> uint8 code, exactly as ``encode_height_u8`` (kept on device)."""
    h = torch.where(valid, height_mm, torch.zeros_like(height_mm))
    return (h / HEIGHT_MM_PER_LEVEL).round().clamp(0, 255).to(torch.uint8)


def fused_prep(
    rgb_u8: Tensor,
    depth_mm: Tensor,
    cam: Camera,
    plane: Tensor,
    params: MotionParams | None,
    *,
    iters: int = DEFAULT_ROW_ITERS,
) -> Tensor:
    """Student input ``(4, H, W)`` uint8: per-row corrected RGB plus height code.

    ``rgb_u8`` is ``(H, W, 3)`` uint8 as captured (rolling shutter), ``depth_mm`` ``(H, W)``
    on the depth-time grid (0 = invalid), ``plane`` the support plane ``(n, d)`` with heights
    positive towards the camera, ``params`` the *estimated* motion calibration (``None`` or
    zero speed: no correction, as R1's ``static`` / ``none`` modes).
    """
    depth = depth_mm.to(torch.float32)
    valid = depth > 0
    filled = torch.where(valid, depth, fill_value(depth))
    points = cam.backproject_depth(filled)
    rgb = rgb_u8.permute(2, 0, 1).to(torch.float32)
    if params is None or params.speed_mm_s == 0:
        rgb_out = rgb_u8.permute(2, 0, 1)
    else:
        u, v = rs_rows(points, cam, params, iters)
        rgb_out = bilinear_zeros(rgb, u, v).clamp(0, 255).round().to(torch.uint8)
    pl = plane.to(points)
    height = points @ pl[:3] + pl[3]
    code = encode_height(height, valid)
    return torch.cat([rgb_out, code[None]], dim=0)


def normalise(x_u8: Tensor, mean: tuple[float, ...], std: tuple[float, ...]) -> Tensor:
    """``(C, H, W)`` uint8 -> float ``(x / 255 - mean) / std`` per channel."""
    m = torch.tensor(mean, dtype=torch.float32, device=x_u8.device)[:, None, None]
    s = torch.tensor(std, dtype=torch.float32, device=x_u8.device)[:, None, None]
    return (x_u8.to(torch.float32) / 255.0 - m) / s


# Vendor input normalisation (rfdetr 76ec898): ImageNet statistics, cycled to four channels.
VENDOR_MEANS = (0.485, 0.456, 0.406, 0.485)
VENDOR_STDS = (0.229, 0.224, 0.225, 0.229)
STUDENT_RESOLUTION = 312


def student_batch(
    x_u8: Tensor,
    *,
    resolution: int = STUDENT_RESOLUTION,
    mean: tuple[float, ...] = VENDOR_MEANS,
    std: tuple[float, ...] = VENDOR_STDS,
) -> Tensor:
    """``(C, H, W)`` uint8 -> the vendor's ``(1, C, r, r)`` network input.

    ``x / 255``, plain bilinear resize (``align_corners=False``, no antialiasing: the default
    of the vendor ``predict``), then per-channel normalisation, as R2 scored the students.
    """
    x = x_u8.to(torch.float32).div(255.0)[None]
    x = torch.nn.functional.interpolate(
        x, size=(resolution, resolution), mode="bilinear", align_corners=False, antialias=False
    )
    m = torch.tensor(mean, dtype=torch.float32, device=x.device)[None, :, None, None]
    s = torch.tensor(std, dtype=torch.float32, device=x.device)[None, :, None, None]
    return (x - m) / s
