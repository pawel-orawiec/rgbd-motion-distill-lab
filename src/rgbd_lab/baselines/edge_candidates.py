"""Permissive edge-segmenter candidates screened in Gate R1.

Licences are recorded in ``benchmarks/PROVENANCE.md``.

* **EfficientViT-SAM L0 / L1** (Apache-2.0): promptable, given the depth-baseline components as
  box + interior-point prompts, exactly like the R0 Teacher's depth-prompted variant.
* **RF-DETR-Seg Nano / Small** (Apache-2.0): COCO-pretrained instance segmenters, evaluated
  class-agnostically; only the score threshold is tuned (on ``val_tune``).

Both are imported lazily so CPU tests never need the packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

EFFICIENTVIT_COMMIT = "de7d7733cc0329f391b33f1f459271562ec27bd5"
SEGMENT_ANYTHING_COMMIT = "dca509fe793f601edb92606367a655c15ac00fdf"
EFFICIENTVIT_HF_REPO = "mit-han-lab/efficientvit-sam"
EFFICIENTVIT_HF_REVISION = "a2f0c5929196a13ef1ffc9338d3f9e482e1e0e68"
RFDETR_COMMIT = "76ec898742bd56e9eee656800fdf2c6f7791d73e"


@dataclass(frozen=True)
class EvitCheckpoint:
    name: str  # efficientvit model-zoo name
    filename: str  # file in EFFICIENTVIT_HF_REPO @ EFFICIENTVIT_HF_REVISION
    sha256: str


@dataclass(frozen=True)
class RfdetrCheckpoint:
    cls_name: str  # rfdetr package class
    url: str
    md5: str  # upstream integrity hash from rfdetr.assets.model_weights
    sha256: str  # pinned at first download (2026-12-04)


EVIT_SAM: dict[str, EvitCheckpoint] = {
    "evit_sam_l0": EvitCheckpoint(
        "efficientvit-sam-l0",
        "efficientvit_sam_l0.pt",
        "c4f994b01a16d48bcf2fbbb089448cfbf58fae5811edfa8113c953b8b8cc64b8",
    ),
    "evit_sam_l1": EvitCheckpoint(
        "efficientvit-sam-l1",
        "efficientvit_sam_l1.pt",
        "fa151df2b9b96896accd505470755cdd293a4c50cdabac95478f3fbd86d9152b",
    ),
}


RFDETR_SEG: dict[str, RfdetrCheckpoint] = {
    "rfdetr_seg_nano": RfdetrCheckpoint(
        "RFDETRSegNano",
        "https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth",
        "9995497791d0ff1664a1d9ddee9cfd20",
        "a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b",
    ),
    "rfdetr_seg_small": RfdetrCheckpoint(
        "RFDETRSegSmall",
        "https://repo.roboflow.com/rfdetr/rf-detr-seg-s-ft.pth",
        "0a2a3006381d0c42853907e700eadd08",
        "6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3",
    ),
}


def evit_predict_prompted(
    predictor: Any, boxes: NDArray[np.float32], points: NDArray[np.float32] | None
) -> tuple[list[NDArray[np.bool_]], list[float]]:
    """Batched single-mask decode for box (+ one positive point) prompts.

    ``predictor`` is an ``EfficientViTSamPredictor`` on which ``set_image`` was called.
    """
    if len(boxes) == 0:
        return [], []
    dev = predictor.device
    b = predictor.apply_boxes_torch(torch.as_tensor(boxes, dtype=torch.float32, device=dev))
    coords = labels = None
    if points is not None:
        coords = predictor.apply_coords_torch(
            torch.as_tensor(points[:, None, :], dtype=torch.float32, device=dev)
        )
        labels = torch.ones((len(points), 1), dtype=torch.int, device=dev)
    masks, ious, _ = predictor.predict_torch(
        point_coords=coords, point_labels=labels, boxes=b, multimask_output=False
    )
    m = masks[:, 0].cpu().numpy().astype(bool)
    s = ious[:, 0].float().cpu().numpy()
    return list(m), [float(x) for x in s]


def rfdetr_class_agnostic(
    detections: Any, *, threshold: float
) -> tuple[list[NDArray[np.bool_]], list[float]]:
    """Masks and scores of a ``supervision.Detections`` above ``threshold``, classes ignored."""
    if detections is None or detections.mask is None or len(detections) == 0:
        return [], []
    keep = np.asarray(detections.confidence) >= threshold
    masks = np.asarray(detections.mask)[keep].astype(bool)
    scores = np.asarray(detections.confidence)[keep].astype(float)
    nonempty = masks.reshape(len(masks), -1).any(axis=1) if len(masks) else np.zeros(0, bool)
    return list(masks[nonempty]), [float(x) for x in scores[nonempty]]
