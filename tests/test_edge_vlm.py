"""VLM crop sampler, parsers and scorer (CPU only, no model)."""

from __future__ import annotations

import numpy as np
import pytest

from rgbd_lab.edge.prep import STUDENT_RESOLUTION, student_batch
from rgbd_lab.edge.vlm import (
    count_in_box,
    crop_box,
    parse_count,
    parse_yes_no,
    score,
    select_instances,
    token_f1,
)


def test_select_is_deterministic_and_stratified() -> None:
    cands = [
        {"scene": s, "frame": f"{s}/{i}", "gt_index": g, "regime": r, "area_px": 1000 + g}
        for s in ("a", "b")
        for i in range(5)
        for g, r in enumerate(("isolated", "cluttered_touching"))
    ]
    cands.append({"scene": "a", "frame": "a/9", "gt_index": 0, "regime": "isolated", "area_px": 10})
    pick = select_instances(cands, n=8)
    assert pick == select_instances(list(reversed(cands)), n=8)
    assert len(pick) == 8 and all(p["area_px"] >= 900 for p in pick)
    assert {(p["regime"], p["scene"]) for p in pick[:4]} == {
        (r, s) for r in ("isolated", "cluttered_touching") for s in ("a", "b")
    }
    assert len(select_instances(cands, n=1000)) == 20


def test_crop_and_count() -> None:
    m = np.zeros((50, 60), bool)
    m[10:20, 20:40] = True
    assert crop_box(m) == (17, 8, 43, 22)
    other = np.zeros_like(m)
    other[18:30, 30:45] = True  # 4 x 13 of its 12 x 15 pixels inside the box: 29 % -> counted
    far = np.zeros_like(m)
    far[40:50, 0:10] = True  # outside the box -> not counted
    assert count_in_box([m, other, far], crop_box(m)) == 2
    with pytest.raises(ValueError):
        crop_box(np.zeros_like(m))


def test_parsers() -> None:
    assert parse_count("There are 3 objects.") == 3 and parse_count("Two.") == 2
    assert parse_count("none visible") is None
    assert parse_yes_no("Yes, slightly.") is True and parse_yes_no("No") is False
    assert parse_yes_no("maybe") is None
    assert token_f1("a round cap", "round cap") == pytest.approx(0.8)


def test_score() -> None:
    def rec(scene: str, unc: str, cor: str) -> dict[str, object]:
        base = {"count": "2", "blur": "no", "shape": "round cap"}
        return {
            "scene": scene,
            "gt_count": 2,
            "answers": {
                "static": base,
                "uncorrected": {"count": unc, "blur": "yes", "shape": "blurry blob"},
                "corrected": {"count": cor, "blur": "no", "shape": "round cap"},
            },
        }

    recs = [rec(s, "3", "2") for s in "abcd" for _ in range(3)]
    out = score(recs)
    assert out["agreement_with_static"]["corrected"]["count"]["point"] == 1.0
    assert out["agreement_with_static"]["uncorrected"]["blur"]["point"] == 0.0
    assert out["corrected_minus_uncorrected"]["shape"]["point"] == 1.0
    assert out["count_accuracy_vs_gt"]["static"]["point"] == 1.0


def test_student_batch_shape_and_values() -> None:
    import torch

    x = torch.full((4, 40, 50), 255, dtype=torch.uint8)
    y = student_batch(x, mean=(0.5,) * 4, std=(0.5,) * 4)
    assert y.shape == (1, 4, STUDENT_RESOLUTION, STUDENT_RESOLUTION)
    assert torch.allclose(y, torch.ones_like(y))
