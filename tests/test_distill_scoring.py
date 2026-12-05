"""R2 scoring rules (CPU): threshold choice, size rule, one-time guard, H2 and H3 verdicts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rgbd_lab.distill.scoring import (
    H3_CELLS,
    OneTimeError,
    choose_threshold,
    h2_verdict,
    h3_verdict,
    one_time_guard,
    size_rule,
)
from rgbd_lab.eval.metrics import FrameEval


def _fe(frame: str, scene: str, hits: dict[str, int], err: float, n_fp: int = 0) -> FrameEval:
    """GT: 2 isolated + 2 touching; ``hits[regime]`` of each matched, with centroid ``err``."""
    regimes = ["isolated", "isolated", "cluttered_touching", "cluttered_touching"]
    matched = [g for g, r in enumerate(regimes) if sum(x == r for x in regimes[:g]) < hits[r]]
    n_pred = len(matched) + n_fp
    iou = np.zeros((n_pred, 4))
    for p, g in enumerate(matched):
        iou[p, g] = 0.9
    errs = [err if g in matched else float("nan") for g in range(4)]
    return FrameEval(
        scene=scene,
        frame=frame,
        n_gt=4,
        n_pred=n_pred,
        gt_regimes=regimes,
        scores=[0.9] * n_pred,
        iou=iou,
        ignore_ioa=[0.0] * n_pred,
        matches={0.5: list(zip(range(len(matched)), matched, strict=True))},
        centroid_err_mm=errs,
        centroid_err_vec_mm=[[e, 0.0, 0.0] for e in errs],
    )


FRAMES = [(f"{s:06d}/{i:06d}", f"{s:06d}") for s in range(5) for i in range(4)]


def _arm(hits: dict[str, int], err: float, n_fp: int = 0) -> list[FrameEval]:
    return [_fe(f, s, hits, err + 0.01 * i, n_fp) for i, (f, s) in enumerate(FRAMES)]


def test_choose_threshold_ties_to_lower() -> None:
    rows = [{"threshold": t, "f1_at_50": f} for t, f in ((0.1, 0.5), (0.2, 0.7), (0.3, 0.70001))]
    assert choose_threshold(rows) == 0.2
    with pytest.raises(ValueError):
        choose_threshold([])


def test_size_rule() -> None:
    assert size_rule(0.79, 0.80)["switch_to_small"] is True
    assert size_rule(0.80, 0.80)["switch_to_small"] is False


def test_one_time_guard(tmp_path: Path) -> None:
    m = tmp_path / "r2" / "test_eval_marker.json"
    one_time_guard(m, {"b": "2", "a": "1"})
    one_time_guard(m, {"a": "1", "b": "2"})  # resume with the same checkpoints
    with pytest.raises(OneTimeError):
        one_time_guard(m, {"a": "1", "b": "3"})


def test_h2_supported_and_falsified() -> None:
    depth = _arm({"isolated": 2, "cluttered_touching": 1}, 5.0)
    good = _arm({"isolated": 2, "cluttered_touching": 2}, 5.2)
    v = h2_verdict(good, depth)
    assert v["verdict"] == "supported" and all(v["checks"].values())
    worse_centroid = _arm({"isolated": 2, "cluttered_touching": 2}, 8.0)
    v = h2_verdict(worse_centroid, depth)
    assert v["verdict"] == "falsified" and not v["checks"]["centroid_p95_not_worse_by_1mm"]
    same = _arm({"isolated": 2, "cluttered_touching": 1}, 5.0)
    assert h2_verdict(same, depth)["checks"]["touching_f1_gain_ci_above_0"] is False


def test_h3_uses_mode_none() -> None:
    hits_hi = {"isolated": 2, "cluttered_touching": 2}
    hits_lo = {"isolated": 2, "cluttered_touching": 1}
    ma = {"none": {c: _arm(hits_hi, 2.0) for c in H3_CELLS}}
    st = {"none": {c: _arm(hits_lo, 4.0) for c in H3_CELLS}}
    ma["per_row"] = {c: _arm(hits_lo, 1.0) for c in H3_CELLS}
    st["per_row"] = {c: _arm(hits_lo, 1.0) for c in H3_CELLS}
    v = h3_verdict(ma, st)
    assert v["verdict"] == "supported" and v["none"]["both_better"]
    assert not v["per_row"]["both_better"]
    v = h3_verdict(st, ma)
    assert v["verdict"] == "falsified"
