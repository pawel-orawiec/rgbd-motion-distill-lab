"""Non-learned depth-geometric instance segmentation (industrial fallback baseline).

Pipeline (pure tensor ops, identical on CPU and GPU):

1. **Support plane**: RANSAC on a random subset of valid depth points, refined by least
   squares on all inliers; the normal is oriented towards the camera.
2. **Height map**: signed distance above the plane; foreground = height > ``height_min_mm``.
3. **Separation**: foreground pixels at depth discontinuities (``edge_jump_mm``) are cut, then
   the remaining cores are eroded by ``erode_px`` to split touching objects.
4. **Connected components** on the cores (max-label propagation with pointer jumping, which
   converges in O(log diameter) steps in practice), small cores removed.
5. **Regrowth**: labels are dilated back into the foreground (geodesic dilation).
6. **Enclosed-part merge** (optional): a component whose surrounding ring contains almost no
   support-plane pixels and is dominated by one larger component (e.g. an insert inside a
   socket hole, cut off by the edge-jump step) is merged into that component.

No learned component and no ground truth is used. Parameters are tuned on ``val_tune`` only.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from rgbd_lab.physics.camera import Camera
from rgbd_lab.physics.motion import depth_jump_map


@dataclass(frozen=True)
class DepthBaselineConfig:
    ransac_hypotheses: int = 256
    ransac_points: int = 4096
    ransac_inlier_mm: float = 4.0
    seed: int = 0
    height_min_mm: float = 6.0
    edge_jump_mm: float = 6.0
    erode_px: int = 2
    min_core_px: int = 150
    grow_iters: int = 8
    max_cc_iters: int = 4096
    score_area_px: float = 2000.0
    merge_enclosed: bool = False
    ring_px: int = 3
    enclosed_floor_frac: float = 0.05
    enclosed_host_frac: float = 0.3

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DepthBaselineOutput:
    masks: Tensor  # (N, H, W) bool
    scores: Tensor  # (N,)
    plane: Tensor  # (4,) n, d with height = n . p + d
    height_mm: Tensor  # (H, W)
    cc_iterations: int


def fit_support_plane(
    points: Tensor, valid: Tensor, cfg: DepthBaselineConfig
) -> tuple[Tensor, Tensor]:
    """RANSAC plane on valid points ``(H, W, 3)``; returns ``(plane(4), inlier mask)``."""
    device = points.device
    pts = points[valid]
    if pts.shape[0] < 3:
        raise ValueError("not enough valid depth points for a support plane")
    # Random draws come from a CPU generator so CPU and GPU runs sample identical hypotheses.
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    n_s = min(cfg.ransac_points, pts.shape[0])
    sample = pts[torch.randint(0, pts.shape[0], (n_s,), generator=gen).to(device)]
    tri = sample[torch.randint(0, n_s, (cfg.ransac_hypotheses, 3), generator=gen).to(device)]
    normal = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = torch.linalg.vector_norm(normal, dim=1, keepdim=True)
    ok = norm[:, 0] > 1e-6
    normal = normal / norm.clamp_min(1e-12)
    d = -(normal * tri[:, 0]).sum(1)
    dist = (sample @ normal.T + d[None]).abs()
    count = (dist < cfg.ransac_inlier_mm).sum(0).masked_fill(~ok, -1)
    best = int(torch.argmax(count))
    n0, d0 = normal[best], d[best]
    inl = ((points @ n0 + d0).abs() < cfg.ransac_inlier_mm) & valid
    q = points[inl]
    centre = q.mean(0)
    cov = (q - centre).T @ (q - centre)
    _, evecs = torch.linalg.eigh(cov)
    n = evecs[:, 0]
    dd = -(n @ centre)
    if dd < 0:  # camera (origin) must lie on the positive side: heights point to the camera
        n, dd = -n, -dd
    inl = ((points @ n + dd).abs() < cfg.ransac_inlier_mm) & valid
    return torch.cat([n, dd[None]]), inl


def _max_pool(x: Tensor, k: int = 3) -> Tensor:
    return F.max_pool2d(x[None, None], k, 1, k // 2)[0, 0]


def connected_components(mask: Tensor, max_iters: int = 4096) -> tuple[Tensor, int]:
    """8-connected component labels (0 = background) via max-label propagation.

    Labels are ``linear index + 1`` of the largest pixel index in the component. Pointer jumping
    (``L[p] <- L[L[p] - 1]``) is valid because every label is the index of a pixel of the same
    component whose own label is at least as large.
    """
    h, w = mask.shape
    idx = torch.arange(1, h * w + 1, device=mask.device, dtype=torch.float32).reshape(h, w)
    lab = torch.where(mask, idx, torch.zeros_like(idx))
    m = mask.to(lab.dtype)
    it = 0
    for it in range(1, max_iters + 1):
        new = _max_pool(lab) * m
        flat = new.reshape(-1)
        jumped = torch.where(flat > 0, flat[(flat.long() - 1).clamp_min(0)], flat)
        new = jumped.reshape(h, w)
        if it % 4 == 0 and torch.equal(new, lab):
            lab = new
            break
        lab = new
    return lab.long(), it


def segment_depth(
    depth_mm: Tensor, cam: Camera, cfg: DepthBaselineConfig = DepthBaselineConfig()
) -> DepthBaselineOutput:
    """Instance masks from a single metric depth map ``(H, W)`` (float32/64, mm, 0 = invalid)."""
    depth = depth_mm.to(torch.float32)
    valid = depth > 0
    points = cam.backproject_depth(depth)
    plane, _ = fit_support_plane(points, valid, cfg)
    height = torch.where(valid, points @ plane[:3] + plane[3], torch.zeros_like(depth))
    fg = valid & (height > cfg.height_min_mm)
    edges = depth_jump_map(depth) > cfg.edge_jump_mm
    core = fg & ~edges
    if cfg.erode_px > 0:
        k = 2 * cfg.erode_px + 1
        core = (-_max_pool(-(core.to(torch.float32)), k)) > 0.5
    labels, iters = connected_components(core, cfg.max_cc_iters)
    flat = labels.reshape(-1)
    area = torch.bincount(flat, minlength=flat.numel() + 1)
    keep = area >= cfg.min_core_px
    keep[0] = False
    labels = torch.where(keep[labels], labels, torch.zeros_like(labels))
    lab_f = labels.to(torch.float32)
    for _ in range(cfg.grow_iters):
        grown = _max_pool(lab_f)
        lab_f = torch.where((lab_f == 0) & fg, grown, lab_f)
    labels = lab_f.long()
    if cfg.merge_enclosed:
        labels = merge_enclosed(labels, valid & (height <= cfg.height_min_mm), cfg)
    ids = torch.unique(labels)
    ids = ids[ids > 0]
    if ids.numel() == 0:
        masks = torch.zeros((0, *depth.shape), dtype=torch.bool, device=depth.device)
    else:
        masks = labels[None] == ids[:, None, None]
    areas = masks.flatten(1).sum(1).to(torch.float32)
    scores = 1.0 - torch.exp(-areas / cfg.score_area_px)
    return DepthBaselineOutput(masks, scores, plane, height, iters)


def merge_enclosed(labels: Tensor, floor: Tensor, cfg: DepthBaselineConfig) -> Tensor:
    """Merge components enclosed by one larger component (no support plane in their ring).

    ``labels`` is ``(H, W)`` int (0 = none); ``floor`` marks valid support-plane pixels. Smaller
    components are processed first so chains (insert -> host -> nothing) resolve correctly.
    """
    ids = torch.unique(labels)
    ids = ids[ids > 0]
    if ids.numel() < 2:
        return labels
    masks = labels[None] == ids[:, None, None]
    k = 2 * cfg.ring_px + 1
    grown = F.max_pool2d(masks.to(torch.float32)[:, None], k, 1, k // 2)[:, 0]
    rings = (grown > 0.5) & ~masks
    ring_n = rings.flatten(1).sum(1).to(torch.float32).clamp_min(1)
    floor_frac = (rings & floor[None]).flatten(1).sum(1).to(torch.float32) / ring_n
    # share of each ring covered by each other component: (N, N)
    share = (rings.flatten(1).to(torch.float32) @ masks.flatten(1).to(torch.float32).T) / ring_n[
        :, None
    ]
    areas = masks.flatten(1).sum(1)
    out = labels.clone()
    parent = {int(i): int(i) for i in ids}
    for i in torch.argsort(areas).tolist():
        if float(floor_frac[i]) > cfg.enclosed_floor_frac:
            continue
        sh = share[i].clone()
        sh[areas <= areas[i]] = -1.0
        j = int(torch.argmax(sh))
        if float(sh[j]) < cfg.enclosed_host_frac:
            continue
        parent[int(ids[i])] = int(ids[j])
    for src in parent:
        dst = src
        while parent[dst] != dst:
            dst = parent[dst]
        if dst != src:
            out = torch.where(labels == src, torch.full_like(labels, dst), out)
    return out


def plane_tilt_deg(plane: Tensor) -> float:
    """Angle between the support-plane normal and the optical axis (0 = exactly top-down)."""
    n = plane[:3] / torch.linalg.vector_norm(plane[:3])
    return math.degrees(math.acos(min(1.0, abs(float(n[2])))))
