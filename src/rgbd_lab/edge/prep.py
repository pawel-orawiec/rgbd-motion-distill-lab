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

from typing import Any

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


def fused_prep_levels(
    rgb_u8: Tensor,
    depth_mm: Tensor,
    cam: Camera,
    plane: Tensor,
    params: MotionParams | None,
    *,
    iters: int = DEFAULT_ROW_ITERS,
) -> Tensor:
    """:func:`fused_prep` before rounding: ``(4, H, W)`` float32 in uint8 level units.

    Used by the parity check (spec R3 §2): a kernel pixel may differ by one level only where
    this value lies within 1e-3 levels of a rounding boundary.
    """
    depth = depth_mm.to(torch.float32)
    valid = depth > 0
    filled = torch.where(valid, depth, fill_value(depth))
    points = cam.backproject_depth(filled)
    rgb = rgb_u8.permute(2, 0, 1).to(torch.float32)
    if params is None or params.speed_mm_s == 0:
        rgb_lv = rgb
    else:
        u, v = rs_rows(points, cam, params, iters)
        rgb_lv = bilinear_zeros(rgb, u, v).clamp(0, 255)
    pl = plane.to(points)
    height = points @ pl[:3] + pl[3]
    h = torch.where(valid, height, torch.zeros_like(height))
    h_lv = (h / HEIGHT_MM_PER_LEVEL).clamp(0, 255)
    return torch.cat([rgb_lv, h_lv[None]], dim=0)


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
    return (
        fused_prep_levels(rgb_u8, depth_mm, cam, plane, params, iters=iters).round().to(torch.uint8)
    )


def kernel_parity(
    kernel_u8: Tensor,
    kernel_levels: Tensor,
    ref_levels: Tensor,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Spec R3 §2 parity of the kernel against the float reference ``fused_prep_levels``.

    1. The kernel's float values before rounding match the reference within ``tol`` on the
       normalised network input (``levels / 255`` then the vendor mean/std per channel).
    2. The kernel's uint8 output is its own floats rounded half to even.
    Then every uint8 difference from the reference is a value that sits on the other side of a
    rounding boundary by less than the float difference: counted and reported, not hidden.
    """
    s = torch.tensor(std, dtype=torch.float32, device=ref_levels.device)[:, None, None]
    norm_err = ((kernel_levels - ref_levels).abs() / 255.0 / s).amax(dim=(1, 2))
    own = (kernel_u8.to(torch.float32) - kernel_levels.round()).abs().max()
    diff = (kernel_u8.to(torch.float32) - ref_levels.round()).abs()
    n = float(diff[0].numel())
    return {
        "normalised_max_abs_per_channel": [float(e) for e in norm_err],
        "levels_max_abs": float((kernel_levels - ref_levels).abs().max()),
        "kernel_rounding_consistent": bool(own == 0),
        "u8_max_level_diff": float(diff.max()),
        "u8_frac_differing_per_channel": [float((diff[c] > 0).sum()) / n for c in range(4)],
        "passes": bool(norm_err.max() <= tol and own == 0 and diff.max() <= 1),
    }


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


def robust_centroids(
    masks: Tensor,
    depth_mm: Tensor,
    cam: Camera,
    *,
    mad_k: float = 3.0,
    z_floor_mm: float = 2.0,
    min_points: int = 20,
) -> Tensor:
    """Batched on-device version of ``robust_centroid_mm`` for ``masks (N, H, W)`` -> ``(N, 3)``.

    Same estimator (median/MAD depth filter, mean of the kept back-projected points, NaN below
    ``min_points``), using only the masked pixels. One ``nonzero`` compacts them; the per-mask
    medians come from one sort of ``mask_index * 2**20 + value`` (float64, exact for depths below
    about 1 km), so each mask's values stay contiguous and ordered. The lower middle value is
    taken for even counts, as ``torch.nanmedian`` does, where NumPy averages the two; that only
    moves the outlier cut-off. Used for S7 timing (spec R3 §1).
    """
    n = masks.shape[0]
    nan = torch.full((n, 3), float("nan"), dtype=torch.float32, device=depth_mm.device)
    if n == 0:
        return nan
    depth = depth_mm.to(torch.float32)
    sel = masks.bool() & (depth > 0)[None]
    mi, pix = sel.flatten(1).nonzero(as_tuple=True)  # ordered by mask, then pixel
    if mi.numel() == 0:
        return nan
    z = depth.flatten()[pix]
    cnt = torch.bincount(mi, minlength=n)
    mid = (torch.cumsum(cnt, 0) - cnt + (cnt - 1).clamp(min=0) // 2).clamp(max=mi.numel() - 1)
    off = mi.to(torch.float64) * float(2**20)

    def lower_median(x: Tensor) -> Tensor:
        return (torch.sort(off + x.to(torch.float64)).values - off).to(torch.float32)[mid]

    med = lower_median(z)
    dev = (z - med[mi]).abs()
    mad = 1.4826 * lower_median(dev)
    cut = torch.clamp(mad_k * mad, min=z_floor_mm)
    keep = (dev <= cut[mi]).to(torch.float64)
    zk = z.to(torch.float64) * keep
    u = (pix % cam.width).to(torch.float64)
    v = (pix // cam.width).to(torch.float64)
    vals = torch.stack([(u - cam.cx) / cam.fx * zk, (v - cam.cy) / cam.fy * zk, zk, keep], dim=1)
    acc = torch.zeros((n, 4), dtype=torch.float64, device=depth.device).index_add_(0, mi, vals)
    kept = acc[:, 3]
    out = (acc[:, :3] / kept.clamp(min=1.0)[:, None]).to(torch.float32)
    return torch.where((kept >= min_points)[:, None], out, nan)
