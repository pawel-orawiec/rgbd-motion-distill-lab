"""Stress report builder on synthetic sweep lines (CPU only)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rgbd_lab.eval.metrics import FrameEval
from rgbd_lab.stress.report import load_lines, method_report, timing_samples

MODES_SHIFT_MM = {"none": 9.0, "frame": 4.0, "per_row": 1.0, "oracle_per_row": 0.5}


def _fe(frame: str, scene: str, shift: float) -> dict[str, object]:
    vecs = [[1.0, shift, 0.0], [0.5, shift, 0.0], [float("nan")] * 3]
    errs = [math.hypot(*v) if all(np.isfinite(v)) else float("nan") for v in vecs]
    return FrameEval(
        scene=scene,
        frame=frame,
        n_gt=3,
        n_pred=2,
        gt_regimes=["isolated", "cluttered_touching", "cluttered_touching"],
        scores=[0.9, 0.8],
        iou=np.array([[0.9, 0.0, 0.0], [0.0, 0.8, 0.0]]),
        ignore_ioa=[0.0, 0.0],
        matches={0.5: [(0, 0), (1, 1)], 0.75: [(0, 0), (1, 1)]},
        centroid_err_mm=errs,
        centroid_err_vec_mm=vecs,
    ).to_dict()


def _line(i: int) -> dict[str, object]:
    frame, scene = f"{i % 4:06d}/{i:06d}", f"{i % 4:06d}"
    cells: dict[str, dict[str, object]] = {"v000": {"static": _fe(frame, scene, 0.0)}}
    for cell, scale in (("v100_t16.7", 0.4), ("v250_t33.3", 1.0)):
        cells[cell] = {m: _fe(frame, scene, s * scale) for m, s in MODES_SHIFT_MM.items()}
    return {
        "frame": frame,
        "scene": scene,
        "evals": {"sam": cells},
        "timing_ms": {"unwarp": {"v000": {"static": 0.1}, "v250_t33.3": {"per_row": 2.0}}},
    }


def test_load_lines_keeps_last_copy(tmp_path: Path) -> None:
    p = tmp_path / "s.jsonl"
    a, b = _line(0), _line(0)
    b["scene"] = "replaced"
    p.write_text(json.dumps(a) + "\n" + json.dumps(_line(1)) + "\n\n" + json.dumps(b) + "\n")
    lines = load_lines(p)
    assert len(lines) == 2 and lines[0]["scene"] == "replaced"


def test_method_report_structure_and_h1() -> None:
    lines = [_line(i) for i in range(12)]
    rep = method_report(lines, "sam")
    assert rep["n_frames"] == 12 and set(rep["cells"]) == {"v100_t16.7", "v250_t33.3"}
    fast = rep["cells"]["v250_t33.3"]
    # Motion-only error is exactly the injected shift (static has shift 0).
    assert fast["none"]["motion_only"]["overall"]["p50_mm"] == pytest.approx(9.0)
    assert fast["per_row"]["motion_only"]["overall"]["max_mm"] == pytest.approx(1.0)
    assert fast["none"]["motion_only"]["n_pairs_undefined"] == 12
    cmp_ = rep["comparisons"]["v250_t33.3"]["per_row-none"]["motion"]
    assert cmp_["n_paired"] == 24 and cmp_["mean_diff_mm"]["point"] == pytest.approx(-8.0)
    h1m = rep["h1"]["motion"]
    # v100: none shift 3.6 mm > 3 and per_row 0.4 mm; v250: 9 mm and 1 mm -> supported.
    assert h1m["verdict"] == "supported"
    # Against GT the 1 mm static x-offset stays: per_row v250 error sqrt(1 + 1) < 3, still ok.
    assert rep["h1"]["gt"]["verdict"] == "supported"
    assert rep["static"]["n_frames"] == 12


def test_timing_samples_skip_static() -> None:
    lines = [_line(i) for i in range(3)]
    assert timing_samples(lines, "unwarp", ["per_row", "static"]) == [2.0, 2.0, 2.0]


def _fe_hits(frame: str, scene: str, n_match: int, n_fp: int) -> FrameEval:
    """3 GT; ``n_match`` matched predictions plus ``n_fp`` background predictions."""
    n_pred = n_match + n_fp
    iou = np.zeros((n_pred, 3))
    for p in range(n_match):
        iou[p, p] = 0.9
    return FrameEval(
        scene=scene,
        frame=frame,
        n_gt=3,
        n_pred=n_pred,
        gt_regimes=["isolated"] * 3,
        scores=[0.9] * n_pred,
        iou=iou,
        ignore_ioa=[0.0] * n_pred,
        matches={0.5: [(p, p) for p in range(n_match)]},
        centroid_err_mm=[1.0] * 3,
        centroid_err_vec_mm=[[1.0, 0.0, 0.0]] * 3,
    )


def test_paired_f1_comparison() -> None:
    from rgbd_lab.stress.metrics import paired_f1_comparison

    frames = [(f"{s:06d}/{i:06d}", f"{s:06d}") for s in range(4) for i in range(3)]
    a = [_fe_hits(f, s, 3, 0) for f, s in frames]  # perfect
    b = [_fe_hits(f, s, 2, 1) for f, s in frames]  # tp 2, fp 1, fn 1 per frame
    r = paired_f1_comparison(a, b, n_boot=200)
    assert r["f1_a"] == 1.0 and math.isclose(r["f1_b"], 4 / 6)
    d = r["diff"]
    assert math.isclose(d["point"], 1 / 3) and d["n_clusters"] == 4 and d["n_frames"] == 12
    assert math.isclose(d["ci95_low"], 1 / 3) and math.isclose(d["ci95_high"], 1 / 3)
    assert paired_f1_comparison(b, a, n_boot=50)["diff"]["point"] < 0
    with pytest.raises(ValueError):
        paired_f1_comparison(a, b[::-1])
