"""CPU tests of the non-learned depth-geometric baseline on synthetic metric scenes."""

from __future__ import annotations

import math

import numpy as np
import torch

from rgbd_lab.baselines.depth_geometric import (
    DepthBaselineConfig,
    connected_components,
    plane_tilt_deg,
    segment_depth,
)
from rgbd_lab.eval import iou_matrix
from rgbd_lab.physics import Camera

CAM = Camera(fx=300.0, fy=300.0, cx=80.0, cy=60.0, width=160, height=120)


def tilted_plane_depth(tilt_deg: float = 20.0, z0: float = 600.0) -> torch.Tensor:
    """Depth of a plane tilted about the camera x axis, passing through (0, 0, z0)."""
    u, v = CAM.pixel_grid(dtype=torch.float64, device=torch.device("cpu"))
    a = math.radians(tilt_deg)
    n = torch.tensor([0.0, math.sin(a), math.cos(a)], dtype=torch.float64)
    ray = torch.stack([(u - CAM.cx) / CAM.fx, (v - CAM.cy) / CAM.fy, torch.ones_like(u)], -1)
    return (n[2] * z0) / (ray @ n)


def add_box(depth: torch.Tensor, r0: int, r1: int, c0: int, c1: int, height: float) -> torch.Tensor:
    """Raise a footprint by ``height`` mm towards the camera (approximate box top)."""
    mask = torch.zeros_like(depth, dtype=torch.bool)
    mask[r0:r1, c0:c1] = True
    depth = depth.clone()
    depth[mask] = depth[mask] - height
    return depth


def boxes_scene() -> tuple[torch.Tensor, list[np.ndarray]]:
    depth = tilted_plane_depth()
    specs = [
        (20, 50, 15, 50, 40.0),  # isolated tall box
        (70, 100, 20, 60, 25.0),  # isolated lower box
        (30, 70, 90, 115, 50.0),  # touching pair, different heights
        (30, 70, 115, 140, 25.0),
    ]
    gts = []
    for r0, r1, c0, c1, hgt in specs:
        depth = add_box(depth, r0, r1, c0, c1, hgt)
        m = np.zeros((CAM.height, CAM.width), dtype=bool)
        m[r0:r1, c0:c1] = True
        gts.append(m)
    return depth, gts


def test_connected_components_counts_and_labels() -> None:
    m = torch.zeros(20, 30, dtype=torch.bool)
    m[2:6, 2:8] = True
    m[10:18, 3:5] = True
    m[10:12, 20:29] = True
    m[12:18, 27:29] = True  # L-shape joined with the bar above -> one component
    lab, iters = connected_components(m)
    ids = torch.unique(lab[lab > 0])
    assert ids.numel() == 3
    assert bool((lab[m] > 0).all()) and bool((lab[~m] == 0).all())
    assert int(lab[11, 20]) == int(lab[17, 28])
    assert iters < 64


def test_plane_recovery_and_instance_masks() -> None:
    depth, gts = boxes_scene()
    cfg = DepthBaselineConfig(min_core_px=30, erode_px=1, grow_iters=3)
    out = segment_depth(depth, CAM, cfg)
    assert abs(plane_tilt_deg(out.plane) - 20.0) < 0.5
    preds = [m.numpy() for m in out.masks]
    iou = iou_matrix(preds, gts, CAM.height * CAM.width)
    assert len(preds) == 4
    assert float(iou.max(axis=0).min()) > 0.85  # every GT box recovered, incl. touching pair
    assert out.scores.shape == (4,) and bool(((out.scores > 0) & (out.scores < 1)).all())


def test_low_objects_below_height_threshold_are_missed() -> None:
    depth = add_box(tilted_plane_depth(), 40, 80, 40, 120, 3.0)  # 3 mm thin part
    out = segment_depth(depth, CAM, DepthBaselineConfig(height_min_mm=6.0, min_core_px=30))
    assert out.masks.shape[0] == 0


def test_invalid_depth_is_never_foreground_and_deterministic() -> None:
    depth, _ = boxes_scene()
    depth[0:10, :] = 0.0
    cfg = DepthBaselineConfig(min_core_px=30, erode_px=1, grow_iters=3)
    a = segment_depth(depth, CAM, cfg)
    b = segment_depth(depth, CAM, cfg)
    assert torch.equal(a.masks, b.masks)
    assert not bool(a.masks[:, 0:10, :].any())


def test_enclosed_insert_is_merged_into_host_but_neighbours_are_not() -> None:
    depth = tilted_plane_depth(0.0)
    depth = add_box(depth, 20, 70, 20, 80, 50.0)  # host: 50 mm tall
    depth = add_box(depth, 35, 55, 40, 60, -28.0)  # insert sunk 28 mm inside the host (22 mm)
    depth = add_box(depth, 20, 70, 100, 140, 40.0)  # separate neighbour on the floor
    base = DepthBaselineConfig(min_core_px=20, erode_px=1, grow_iters=3)
    off = segment_depth(depth, CAM, base)
    on = segment_depth(
        depth, CAM, DepthBaselineConfig(**{**base.as_dict(), "merge_enclosed": True})
    )
    assert off.masks.shape[0] == 3  # host, insert, neighbour
    assert on.masks.shape[0] == 2
    host = on.masks[on.masks[:, 45, 50]][0]
    assert bool(host[45, 50]) and bool(host[25, 25])  # insert and host share one mask
    assert not bool(host[45, 120])
