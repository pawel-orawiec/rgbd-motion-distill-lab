"""Fused R3 pre-processing as one OpenAI Triton kernel (spec R3 §2).

Per depth pixel, in one pass: fill invalid depth, back-project, solve the rolling-shutter row
with ``ITERS`` fixed-point steps, sample the RGB image bilinearly (zeros outside, as
``grid_sample(align_corners=True)``), round to uint8 (half to even, as ``torch.round`` in the
R2 path), and encode the height above the support plane at 0.5 mm per level. Output
``(4, H, W)`` uint8, identical in meaning to :func:`rgbd_lab.edge.prep.fused_prep`, which is
the parity reference. ``levels=True`` stores the float values before rounding instead, for the
parity check against :func:`rgbd_lab.edge.prep.fused_prep_levels`.

When no CUDA device is visible the module switches Triton to its interpreter before the kernel
is defined, so the same kernel runs in CPU-only tests (the workstation GPU is never used).
"""

from __future__ import annotations

import os

import torch
from torch import Tensor

if not torch.cuda.is_available():  # CPU-only: run the kernel in Triton's interpreter
    os.environ.setdefault("TRITON_INTERPRET", "1")

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from rgbd_lab.distill.height import HEIGHT_MM_PER_LEVEL  # noqa: E402
from rgbd_lab.edge.prep import DEFAULT_ROW_ITERS, fill_value  # noqa: E402
from rgbd_lab.physics.camera import Camera  # noqa: E402
from rgbd_lab.physics.motion import MotionParams  # noqa: E402

DEFAULT_BLOCK = 1024


@triton.jit
def _tap(rgb_ptr, xi, yi, w_, H, W, m):  # type: ignore[no-untyped-def]
    inside = m & (xi >= 0) & (xi <= W - 1) & (yi >= 0) & (yi <= H - 1)
    xc = tl.minimum(tl.maximum(xi, 0), W - 1).to(tl.int32)
    yc = tl.minimum(tl.maximum(yi, 0), H - 1).to(tl.int32)
    base = (yc * W + xc) * 3
    r = tl.load(rgb_ptr + base, mask=inside, other=0).to(tl.float32)
    g = tl.load(rgb_ptr + base + 1, mask=inside, other=0).to(tl.float32)
    b = tl.load(rgb_ptr + base + 2, mask=inside, other=0).to(tl.float32)
    w_in = tl.where(inside, w_, 0.0)
    return w_in * r, w_in * g, w_in * b


@triton.jit
def _rne(x):  # type: ignore[no-untyped-def]
    """Round half to even (``torch.round``), built from floor so the interpreter runs it too."""
    f = tl.floor(x)
    d = x - f
    odd = f - 2.0 * tl.floor(f * 0.5)
    return tl.where(d > 0.5, f + 1.0, tl.where(d < 0.5, f, f + odd))


@triton.jit  # type: ignore[untyped-decorator]
def _fused_prep_kernel(  # type: ignore[no-untyped-def]
    rgb_ptr,
    depth_ptr,
    out_ptr,
    H,
    W,
    fx,
    fy,
    cx,
    cy,
    fill,
    nx,
    ny,
    nz,
    pd,
    vx,
    vy,
    vz,
    tau,
    t_ro,
    inv_level,
    STATIC: tl.constexpr,
    LEVELS: tl.constexpr,
    ITERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = H * W
    m = idx < n
    u = (idx % W).to(tl.float32)
    v = (idx // W).to(tl.float32)
    d = tl.load(depth_ptr + idx, mask=m, other=0.0)
    valid = d > 0
    z = tl.where(valid, d, fill)
    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    if STATIC:
        r = tl.load(rgb_ptr + idx * 3, mask=m, other=0).to(tl.float32)
        g = tl.load(rgb_ptr + idx * 3 + 1, mask=m, other=0).to(tl.float32)
        b = tl.load(rgb_ptr + idx * 3 + 2, mask=m, other=0).to(tl.float32)
    else:
        vp = fy * y / z + cy
        t = tau + (vp / (H - 1) - 0.5) * t_ro
        for _ in tl.static_range(ITERS):
            vp = fy * (y + vy * t) / (z + vz * t) + cy
            t = tau + (vp / (H - 1) - 0.5) * t_ro
        zt = z + vz * t
        up = fx * (x + vx * t) / zt + cx
        vp = fy * (y + vy * t) / zt + cy
        x0 = tl.floor(up)
        y0 = tl.floor(vp)
        wx = up - x0
        wy = vp - y0
        r0, g0, b0 = _tap(rgb_ptr, x0, y0, (1.0 - wx) * (1.0 - wy), H, W, m)
        r1, g1, b1 = _tap(rgb_ptr, x0 + 1.0, y0, wx * (1.0 - wy), H, W, m)
        r2, g2, b2 = _tap(rgb_ptr, x0, y0 + 1.0, (1.0 - wx) * wy, H, W, m)
        r3, g3, b3 = _tap(rgb_ptr, x0 + 1.0, y0 + 1.0, wx * wy, H, W, m)
        r = tl.minimum(tl.maximum(r0 + r1 + r2 + r3, 0.0), 255.0)
        g = tl.minimum(tl.maximum(g0 + g1 + g2 + g3, 0.0), 255.0)
        b = tl.minimum(tl.maximum(b0 + b1 + b2 + b3, 0.0), 255.0)
    h = nx * x + ny * y + nz * z + pd
    h = tl.where(valid, h, 0.0)
    code = tl.minimum(tl.maximum(h * inv_level, 0.0), 255.0)
    if LEVELS:
        tl.store(out_ptr + idx, r, mask=m)
        tl.store(out_ptr + n + idx, g, mask=m)
        tl.store(out_ptr + 2 * n + idx, b, mask=m)
        tl.store(out_ptr + 3 * n + idx, code, mask=m)
    else:
        tl.store(out_ptr + idx, _rne(r).to(tl.uint8), mask=m)
        tl.store(out_ptr + n + idx, _rne(g).to(tl.uint8), mask=m)
        tl.store(out_ptr + 2 * n + idx, _rne(b).to(tl.uint8), mask=m)
        tl.store(out_ptr + 3 * n + idx, _rne(code).to(tl.uint8), mask=m)


def fused_prep_triton(
    rgb_u8: Tensor,
    depth_mm: Tensor,
    cam: Camera,
    plane: Tensor,
    params: MotionParams | None,
    *,
    iters: int = DEFAULT_ROW_ITERS,
    block: int = DEFAULT_BLOCK,
    out: Tensor | None = None,
    levels: bool = False,
) -> Tensor:
    """Triton version of :func:`rgbd_lab.edge.prep.fused_prep` (same arguments, same output).

    ``levels=True`` returns the float32 values before rounding (``fused_prep_levels``).
    """
    h, w = cam.height, cam.width
    if tuple(rgb_u8.shape) != (h, w, 3) or tuple(depth_mm.shape) != (h, w):
        raise ValueError("rgb (H, W, 3) and depth (H, W) must match the camera grid")
    rgb = rgb_u8.contiguous()
    depth = depth_mm.to(torch.float32).contiguous()
    if out is None:
        dtype = torch.float32 if levels else torch.uint8
        out = torch.empty((4, h, w), dtype=dtype, device=rgb.device)
    static = params is None or params.speed_mm_s == 0
    vel = (
        (0.0, 0.0, 0.0) if params is None else tuple(params.velocity(dtype=torch.float64).tolist())
    )
    pl = [float(c) for c in plane.detach().to("cpu", torch.float64)]
    grid = (triton.cdiv(h * w, block),)
    _fused_prep_kernel[grid](
        rgb,
        depth,
        out,
        h,
        w,
        cam.fx,
        cam.fy,
        cam.cx,
        cam.cy,
        float(fill_value(depth)),
        pl[0],
        pl[1],
        pl[2],
        pl[3],
        vel[0],
        vel[1],
        vel[2],
        0.0 if params is None else params.tau_dc_s,
        0.0 if params is None else params.t_ro_s,
        1.0 / HEIGHT_MM_PER_LEVEL,
        STATIC=static,
        LEVELS=levels,
        ITERS=iters,
        BLOCK=block,
    )
    return out
