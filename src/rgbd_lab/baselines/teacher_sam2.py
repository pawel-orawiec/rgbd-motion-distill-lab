"""SAM 2.1 (Apache-2.0) Teacher variants for class-agnostic RGB-D instance masks.

Variants (no learned component other than the pinned SAM 2.1 checkpoint):

* ``amg_depth_filter``: SAM 2.1 automatic mask generation on RGB, then a depth-assisted filter:
  masks whose median height above the (depth-RANSAC) support plane is below the threshold are
  dropped (belt / table regions), masks larger than ``max_area_frac`` of the image are
  dropped, and duplicates are suppressed greedily by score (mask IoU > ``nms_iou`` or a
  candidate lying >= ``contain_frac`` inside an already kept mask).
* ``depth_prompted``: one box + centre-point prompt per depth-baseline component.
* ``gt_box_prompted``: **oracle ceiling** - prompts are the ground-truth visible boxes. It uses
  test labels as input and is reported only as an upper bound of Teacher mask quality.

This module needs the ``sam2`` package and a CUDA device; it is never imported by CPU tests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray


@dataclass(frozen=True)
class AmgConfig:
    points_per_side: int = 32
    points_per_batch: int = 128
    pred_iou_thresh: float = 0.8
    stability_score_thresh: float = 0.92
    box_nms_thresh: float = 0.7
    min_mask_region_area: int = 100
    height_min_mm: float = 6.0
    max_area_frac: float = 0.3
    nms_iou: float = 0.5
    contain_frac: float = 0.8

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_sam2(config_name: str, checkpoint: str, device: str = "cuda") -> Any:
    from sam2.build_sam import build_sam2 as _build

    return _build(config_name, checkpoint, device=device)


def make_amg(model: Any, cfg: AmgConfig) -> Any:
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    return SAM2AutomaticMaskGenerator(
        model,
        points_per_side=cfg.points_per_side,
        points_per_batch=cfg.points_per_batch,
        pred_iou_thresh=cfg.pred_iou_thresh,
        stability_score_thresh=cfg.stability_score_thresh,
        box_nms_thresh=cfg.box_nms_thresh,
        min_mask_region_area=cfg.min_mask_region_area,
        multimask_output=True,
    )


def depth_filter_and_dedupe(
    masks: list[NDArray[np.bool_]],
    scores: list[float],
    height_mm: NDArray[np.floating],
    valid_depth: NDArray[np.bool_],
    cfg: AmgConfig,
) -> tuple[list[NDArray[np.bool_]], list[float]]:
    """Depth-assisted filter and greedy mask NMS (pure numpy, deterministic)."""
    hw = height_mm.size
    cand: list[tuple[float, NDArray[np.bool_]]] = []
    for m, s in zip(masks, scores, strict=True):
        area = int(m.sum())
        if area == 0 or area > cfg.max_area_frac * hw:
            continue
        hv = height_mm[m & valid_depth]
        if hv.size == 0 or float(np.median(hv)) < cfg.height_min_mm:
            continue
        cand.append((float(s), m))
    cand.sort(key=lambda x: -x[0])
    kept: list[NDArray[np.bool_]] = []
    kept_scores: list[float] = []
    for s, m in cand:
        m_area = float(m.sum())
        drop = False
        for k in kept:
            inter = float((m & k).sum())
            if inter == 0:
                continue
            union = m_area + float(k.sum()) - inter
            if inter / union > cfg.nms_iou or inter / m_area >= cfg.contain_frac:
                drop = True
                break
        if not drop:
            kept.append(m)
            kept_scores.append(s)
    return kept, kept_scores


def amg_masks(amg: Any, rgb: NDArray[np.uint8]) -> tuple[list[NDArray[np.bool_]], list[float]]:
    out = amg.generate(rgb)
    masks = [np.asarray(o["segmentation"], dtype=bool) for o in out]
    scores = [float(o["predicted_iou"]) * float(o["stability_score"]) for o in out]
    return masks, scores


def prompt_points_from_masks(
    masks: NDArray[np.bool_],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Boxes ``(N, 4)`` xyxy and one interior point ``(N, 2)`` per mask (nearest to centroid)."""
    boxes = np.zeros((len(masks), 4), dtype=np.float32)
    pts = np.zeros((len(masks), 2), dtype=np.float32)
    for i, m in enumerate(masks):
        vv, uu = np.nonzero(m)
        boxes[i] = (uu.min(), vv.min(), uu.max(), vv.max())
        cu, cv = uu.mean(), vv.mean()
        j = int(np.argmin((uu - cu) ** 2 + (vv - cv) ** 2))
        pts[i] = (uu[j], vv[j])
    return boxes, pts


def predict_prompted(
    predictor: Any,
    boxes: NDArray[np.float32],
    points: NDArray[np.float32] | None,
) -> tuple[list[NDArray[np.bool_]], list[float]]:
    """Single-mask decode for a batch of box (+ optional positive point) prompts.

    ``predictor.set_image`` must have been called for the current frame.
    """
    if len(boxes) == 0:
        return [], []
    kw: dict[str, Any] = {"box": boxes, "multimask_output": False}
    if points is not None:
        kw["point_coords"] = points[:, None, :]
        kw["point_labels"] = np.ones((len(points), 1), dtype=np.int32)
    masks, ious, _ = predictor.predict(**kw)
    masks = np.asarray(masks)
    ious = np.asarray(ious)
    if masks.ndim == 3:  # single prompt: (1, H, W)
        masks = masks[None]
        ious = ious[None]
    return [m[0] > 0.5 for m in masks], [float(s[0]) for s in ious]


def autocast_ctx() -> Any:
    return torch.autocast("cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bfloat16)
