"""R2 summary generator on synthetic evidence (CPU only)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from rgbd_lab.distill.scoring import H3_CELLS, h2_verdict, h3_verdict
from rgbd_lab.distill.summary import build_r2_summary, render_r2_markdown
from rgbd_lab.eval import aggregate
from rgbd_lab.eval.metrics import FrameEval
from rgbd_lab.stress.metrics import paired_f1_comparison, paired_mode_comparison
from rgbd_lab.stress.report import method_report

ARMS = ("student_static", "student_motion_aware", "student_gt_ref")
LOCK = "a" * 64
PROV = {"platform": "colab_l4_sm89", "gpu_name": "NVIDIA L4"}
LAT = {
    "n_timed": 3,
    "p50_ms": 1.0,
    "p95_ms": 2.0,
    "p99_ms": 2.5,
    "max_ms": 3.0,
    "miss_rate_33ms": 0.0,
    "miss_rate_10ms": 0.0,
}


def _fe(frame: str, scene: str, shift: float, hit_touching: bool = True) -> FrameEval:
    vecs = [[1.0, shift, 0.0], [0.5, shift, 0.0]]
    pairs = [(0, 0), (1, 1)] if hit_touching else [(0, 0)]
    return FrameEval(
        scene=scene,
        frame=frame,
        n_gt=2,
        n_pred=2,
        gt_regimes=["isolated", "cluttered_touching"],
        scores=[0.9, 0.8],
        iou=np.array([[0.9, 0.0], [0.0, 0.8 if hit_touching else 0.1]]),
        ignore_ioa=[0.0, 0.0],
        matches={0.5: pairs, 0.75: pairs},
        centroid_err_mm=[
            math.hypot(*v) if g < len(pairs) else math.nan for g, v in enumerate(vecs)
        ],
        centroid_err_vec_mm=[v if g < len(pairs) else [math.nan] * 3 for g, v in enumerate(vecs)],
    )


def _lines(arm_shift: dict[str, float], n: int = 12) -> list[dict[str, Any]]:
    out = []
    for i in range(n):
        frame, scene = f"{i % 4:06d}/{i:06d}", f"{i % 4:06d}"
        evals: dict[str, Any] = {}
        for arm, s in arm_shift.items():
            cells: dict[str, Any] = {"v000": {"static": _fe(frame, scene, 0.0).to_dict()}}
            for cell in H3_CELLS:
                cells[cell] = {
                    "none": _fe(frame, scene, 6.0 * s).to_dict(),
                    "per_row": _fe(frame, scene, 0.5).to_dict(),
                }
            evals[arm] = cells
        out.append({"frame": frame, "scene": scene, "evals": evals})
    return out


def _ev(lines: list[dict[str, Any]], arm: str, cell: str, mode: str) -> list[FrameEval]:
    return [FrameEval.from_dict(ln["evals"][arm][cell][mode]) for ln in lines]


def _pair(a: list[FrameEval], b: list[FrameEval]) -> dict[str, Any]:
    return {
        "f1_overall": paired_f1_comparison(a, b),
        "f1_touching": paired_f1_comparison(a, b, group="cluttered_touching"),
        "centroid_vs_gt": paired_mode_comparison(a, b, ref="gt"),
    }


def _write(art: Path, name: str, rec: dict[str, Any]) -> None:
    (art / name).write_text(json.dumps(rec, allow_nan=True))


def _setup(tmp_path: Path, *, with_test: bool) -> Path:
    art = tmp_path / "artifacts" / "r2"
    art.mkdir(parents=True)
    lines = _lines({"student_static": 1.0, "student_motion_aware": 0.3, "student_gt_ref": 1.0})
    agg = aggregate(_ev(lines, "student_static", "v000", "static"))
    _write(
        art,
        "teacher_choice_val.json",
        {
            "rule": "fixed",
            "chosen": "sam2_depth_prompted",
            "f1_at_50": {"sam2_depth_prompted": 0.8},
        },
    )
    _write(
        art,
        "val_students.json",
        {
            "provenance": {"platform": "colab_a100_sm80"},
            "lock_content_sha256": LOCK,
            "objective": "overall F1",
            "size_rule": {
                "rule": "r",
                "student_static_nano_f1": 0.9,
                "depth_geometric_f1": 0.8,
                "switch_to_small": False,
            },
            "frozen_checkpoints": {a: f"{i}" * 64 for i, a in enumerate(ARMS)},
            "arms": {a: {"chosen_threshold": 0.4, "clean": agg, "motion_m0": agg} for a in ARMS},
        },
    )
    for i, a in enumerate(ARMS):
        _write(
            art,
            f"train_{a}.json",
            {
                "arm": a,
                "labels": "gt" if a == "student_gt_ref" else "teacher",
                "motion": a == "student_motion_aware",
                "run_meta": {"settings": {"epochs": 12}, "wall_seconds": 7200.0},
                "selection": {
                    "epoch": 1,
                    "consistent_with_curve": True,
                    "val_metrics": {"val/ema_segm_mAP_50_95": 0.7},
                },
                "checkpoint": {"sha256": f"{i}" * 64},
            },
        )
    if not with_test:
        return art
    common = {"lock_content_sha256": LOCK, "stress_lock_content_sha256": "b" * 64}
    for a in ARMS:
        _write(
            art,
            f"stress_{a}.json",
            {**method_report(lines, a), **common, "provenance_sweep": PROV, "threshold": 0.4},
        )
    depth = [
        _fe(e.frame, e.scene, 0.0, hit_touching=False)
        for e in _ev(lines, ARMS[0], "v000", "static")
    ]
    comps: dict[str, Any] = {}
    for a in ARMS:
        comps[f"{a}-depth_geometric"] = {
            "v000/static": _pair(_ev(lines, a, "v000", "static"), depth)
        }
        comps[f"{a}-sam2_depth_prompted"] = {
            "v000/static": _pair(_ev(lines, a, "v000", "static"), depth)
        }
    per_arm = {
        a: {m: {c: _ev(lines, a, c, m) for c in H3_CELLS} for m in ("none", "per_row")}
        for a in ("student_motion_aware", "student_static")
    }
    verdicts = {
        "h2": h2_verdict(_ev(lines, "student_static", "v000", "static"), depth),
        "h3": h3_verdict(per_arm["student_motion_aware"], per_arm["student_static"]),
    }
    _write(
        art,
        "comparisons.json",
        {**common, "provenance_sweep": PROV, "comparisons": comps, "verdicts": verdicts},
    )
    _write(
        art,
        "student_timing.json",
        {
            **common,
            "platform": "colab_l4_sm89",
            "scope": "batch 1",
            "peak_vram_gib": 1.0,
            "height_channel": LAT,
            **{f"predict_{a}": LAT for a in ARMS},
        },
    )
    return art


def test_summary_before_test_eval(tmp_path: Path) -> None:
    art = _setup(tmp_path, with_test=False)
    s = build_r2_summary(art, tmp_path)
    assert s["test_eval"] is None
    assert [r["arm"] for r in s["training"]] == list(ARMS)
    assert all(r["frozen"] and r["selected_epoch"] == 2 for r in s["training"])
    md = render_r2_markdown(s)
    assert "Nano stays" in md and "test_eval` (scored once" not in md


def test_summary_with_test_eval(tmp_path: Path) -> None:
    art = _setup(tmp_path, with_test=True)
    s = build_r2_summary(art, tmp_path)
    t = s["test_eval"]
    assert t["h2"]["verdict"] == "supported"  # student hits touching parts, depth misses them
    assert t["h3"]["none"]["centroid_p95_diff_mm"]["point"] < 0  # smaller shift for motion arm
    assert t["reference_static"]["depth_geometric"]["f1_at_50"]["cluttered_touching"] == 0.0
    assert set(t["arms"]) == set(ARMS)
    assert len(s["sources"]) == 2 + len(ARMS) + len(ARMS) + 2
    md = render_r2_markdown(s)
    assert "### H2: **supported**" in md and "### H3:" in md and "predict_student_gt_ref" in md
