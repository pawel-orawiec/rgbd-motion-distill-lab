"""COCO instance annotations with uncompressed RLE masks (pure numpy; no pycocotools needed).

COCO RLE runs over the mask in column-major (Fortran) order and always starts with a run of
zeros (possibly of length 0). RF-DETR's loader accepts this form directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

CATEGORY = {"id": 1, "name": "part", "supercategory": "part"}


def mask_to_rle(mask: NDArray[np.bool_]) -> dict[str, Any]:
    h, w = mask.shape
    flat = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    runs = np.diff(bounds).tolist()
    if flat.size and flat[0] == 1:
        runs = [0, *runs]
    return {"counts": [int(r) for r in runs], "size": [int(h), int(w)]}


def rle_to_mask(rle: dict[str, Any]) -> NDArray[np.bool_]:
    h, w = rle["size"]
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for r in rle["counts"]:
        if val:
            flat[pos : pos + r] = True
        pos += r
        val = not val
    out: NDArray[np.bool_] = flat.reshape((w, h)).T
    return out


def bbox_xywh(mask: NDArray[np.bool_]) -> list[float]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x0, y0 = float(xs.min()), float(ys.min())
    return [x0, y0, float(xs.max()) - x0 + 1.0, float(ys.max()) - y0 + 1.0]


def annotations_for_image(
    image_id: int,
    masks: Sequence[NDArray[np.bool_]],
    first_ann_id: int,
    scores: Sequence[float] | None = None,
    crowd: Sequence[bool] | None = None,
) -> list[dict[str, Any]]:
    """One single-category annotation per non-empty mask (empty masks are dropped).

    ``crowd`` marks ignore regions (``iscrowd = 1``): COCO evaluation neither rewards nor
    penalises detections on them, and RF-DETR's training targets drop them.
    """
    out: list[dict[str, Any]] = []
    for i, m in enumerate(masks):
        area = int(np.count_nonzero(m))
        if area == 0:
            continue
        ann: dict[str, Any] = {
            "id": first_ann_id + len(out),
            "image_id": int(image_id),
            "category_id": CATEGORY["id"],
            "segmentation": mask_to_rle(m),
            "area": float(area),
            "bbox": bbox_xywh(m),
            "iscrowd": int(bool(crowd[i])) if crowd is not None else 0,
        }
        if scores is not None:
            ann["score"] = float(scores[i])
        out.append(ann)
    return out


def coco_dataset(
    images: list[dict[str, Any]], annotations: list[dict[str, Any]], info: dict[str, Any]
) -> dict[str, Any]:
    ids = [im["id"] for im in images]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image ids")
    known = set(ids)
    if any(a["image_id"] not in known for a in annotations):
        raise ValueError("annotation refers to an unknown image id")
    return {
        "info": info,
        "images": images,
        "annotations": annotations,
        "categories": [CATEGORY],
    }
