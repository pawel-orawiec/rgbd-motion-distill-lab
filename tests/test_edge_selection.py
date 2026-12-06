"""Pre-registered R3 selection rule and H4 verdict on synthetic evidence (CPU only)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rgbd_lab.edge.selection import accuracy_check, h4_verdict, passes_all, select_variant
from rgbd_lab.eval.metrics import FrameEval


def _fe(i: int, shift: float, hit: bool = True) -> FrameEval:
    pairs = [(0, 0), (1, 1)] if hit else [(0, 0)]
    vecs = [[1.0 + shift, 0.0, 0.0], [0.5 + shift, 0.0, 0.0]]
    return FrameEval(
        scene=f"{i % 3:06d}",
        frame=f"{i % 3:06d}/{i:06d}",
        n_gt=2,
        n_pred=2,
        gt_regimes=["isolated", "cluttered_touching"],
        scores=[0.9, 0.8],
        iou=np.array([[0.9, 0.0], [0.0, 0.8 if hit else 0.1]]),
        ignore_ioa=[0.0, 0.0],
        matches={0.5: pairs, 0.75: pairs},
        centroid_err_mm=[
            math.hypot(*v) if g < len(pairs) else math.nan for g, v in enumerate(vecs)
        ],
        centroid_err_vec_mm=[v if g < len(pairs) else [math.nan] * 3 for g, v in enumerate(vecs)],
    )


REF = [_fe(i, 0.0) for i in range(12)]


def test_identical_variant_passes() -> None:
    c = accuracy_check(REF, REF)
    assert c["rel_f1_loss"] == 0.0 and c["centroid_drift_p95_mm"] == 0.0 and c["passes"]


def test_drift_and_f1_loss_fail() -> None:
    assert not accuracy_check([_fe(i, 0.5) for i in range(12)], REF)["passes"]  # 0.5 mm drift
    assert accuracy_check([_fe(i, 0.2) for i in range(12)], REF)["passes"]  # 0.2 mm drift
    lossy = [_fe(i, 0.0, hit=i % 4 != 0) for i in range(12)]  # misses 3 of 24 instances
    c = accuracy_check(lossy, REF)
    assert c["rel_f1_loss"] > 0.015 and not c["passes"]
    with pytest.raises(ValueError):
        accuracy_check(REF[:5], REF)


def test_passes_all_needs_both_references() -> None:
    ok = {"passes": True}
    assert passes_all({"fp32_vendor": ok, "bf16_eager": ok})
    assert not passes_all({"fp32_vendor": ok, "bf16_eager": {"passes": False}})
    with pytest.raises(ValueError):
        passes_all({"fp32_vendor": ok})


def test_selection_rule() -> None:
    cands = {
        "bf16_eager": {"p99_ms": 12.0, "passes": True},
        "int8_ptq": {"p99_ms": 6.05, "passes": True},
        "fp8_l4": {"p99_ms": 6.0, "passes": True},
        "bf16_compile": {"p99_ms": 5.0, "passes": False},
    }
    s = select_variant(cands)
    assert s["selected"] == "int8_ptq"  # FP8 is faster by < 0.1 ms: the tie goes to INT8
    cands["fp8_l4"]["p99_ms"] = 5.5
    assert select_variant(cands)["selected"] == "fp8_l4"
    assert select_variant({"a": {"p99_ms": 1.0, "passes": False}})["selected"] is None


def test_h4_verdict() -> None:
    ok = {"v000": {"passes": True}, "v200_t33.3": {"passes": True}}
    assert h4_verdict(8.0, 12.0, ok)["latency_met_by"] == "budget"
    v = h4_verdict(11.0, 30.0, ok)
    assert v["verdict"] == "met" and v["latency_met_by"] == "speedup"
    assert h4_verdict(11.0, 20.0, ok)["verdict"] == "missed"
    assert h4_verdict(8.0, 12.0, {**ok, "v250_t33.3": {"passes": False}})["verdict"] == "missed"


def test_mixed_fp8_also_loses_ties() -> None:
    cands = {
        "fp8_l4_mixed": {"p99_ms": 6.00, "passes": True},
        "int8_ptq": {"p99_ms": 6.05, "passes": True},
    }
    assert select_variant(cands)["selected"] == "int8_ptq"
