"""Edge-candidate adapters with fake predictors (CPU only; no third-party packages)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from rgbd_lab.baselines.edge_candidates import (
    EVIT_SAM,
    RFDETR_SEG,
    evit_predict_prompted,
    rfdetr_class_agnostic,
)


class FakeEvitPredictor:
    """Mimics ``EfficientViTSamPredictor``: transforms scale by 0.5, masks fill the box."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_boxes_torch(self, b: torch.Tensor) -> torch.Tensor:
        return b * 0.5

    def apply_coords_torch(self, c: torch.Tensor) -> torch.Tensor:
        return c * 0.5

    def predict_torch(self, **kw: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.calls.append(kw)
        boxes = kw["boxes"] * 2.0
        n = len(boxes)
        masks = torch.zeros((n, 1, 8, 8), dtype=torch.bool)
        for i, (x0, y0, x1, y1) in enumerate(boxes.round().int().tolist()):
            masks[i, 0, y0:y1, x0:x1] = True
        ious = torch.linspace(0.9, 0.5, n)[:, None]
        return masks, ious, torch.zeros((n, 1, 2, 2))


def test_evit_prompted_shapes_and_transforms() -> None:
    pred = FakeEvitPredictor()
    boxes = np.array([[0, 0, 4, 4], [2, 2, 8, 6]], np.float32)
    pts = np.array([[1, 1], [5, 4]], np.float32)
    masks, scores = evit_predict_prompted(pred, boxes, pts)
    assert len(masks) == 2 and masks[0].shape == (8, 8) and masks[0].dtype == bool
    assert masks[0][:4, :4].all() and masks[0].sum() == 16
    assert scores[0] > scores[1]
    call = pred.calls[0]
    assert call["multimask_output"] is False
    assert call["point_coords"].shape == (2, 1, 2)
    assert torch.equal(call["point_labels"], torch.ones((2, 1), dtype=torch.int))
    torch.testing.assert_close(call["boxes"], torch.as_tensor(boxes) * 0.5)


def test_evit_prompted_empty_and_box_only() -> None:
    pred = FakeEvitPredictor()
    assert evit_predict_prompted(pred, np.zeros((0, 4), np.float32), None) == ([], [])
    assert pred.calls == []
    masks, _ = evit_predict_prompted(pred, np.array([[0, 0, 2, 2]], np.float32), None)
    assert len(masks) == 1 and pred.calls[0]["point_coords"] is None


@dataclass
class FakeDetections:
    mask: np.ndarray | None
    confidence: np.ndarray
    class_id: np.ndarray

    def __len__(self) -> int:
        return len(self.confidence)


def test_rfdetr_class_agnostic_threshold_and_empty_masks() -> None:
    m = np.zeros((4, 5, 5), bool)
    m[0, :2, :2] = True
    m[1, 2:, 2:] = True
    m[3, 0, 0] = True  # m[2] stays empty and must be dropped
    det = FakeDetections(m, np.array([0.9, 0.3, 0.8, 0.29]), np.array([1, 7, 7, 3]))
    masks, scores = rfdetr_class_agnostic(det, threshold=0.3)
    assert scores == [0.9, 0.3]  # >= threshold, empty mask dropped, classes ignored
    assert masks[0].sum() == 4 and masks[1].sum() == 9
    assert rfdetr_class_agnostic(det, threshold=0.95) == ([], [])
    assert rfdetr_class_agnostic(None, threshold=0.1) == ([], [])
    no_masks = FakeDetections(None, np.array([0.9]), np.array([0]))
    assert rfdetr_class_agnostic(no_masks, threshold=0.1) == ([], [])


def test_checkpoint_pins_complete() -> None:
    for ck in EVIT_SAM.values():
        assert len(ck.sha256) == 64 and ck.filename.endswith(".pt")
    for rk in RFDETR_SEG.values():
        assert len(rk.sha256) == 64 and len(rk.md5) == 32
        assert rk.url.startswith("https://repo.roboflow.com/rfdetr/rf-detr-seg-")
