"""R2 scoring rules, fixed before any student is trained (spec R2 §6).

* threshold choice on ``val_tune`` (never ``test_eval``);
* the Nano -> Small size rule (ADR-0002 §6);
* the one-time ``test_eval`` guard;
* the pre-registered H2 and H3 verdicts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rgbd_lab.eval.metrics import FrameEval
from rgbd_lab.stress.metrics import paired_f1_comparison, paired_mode_comparison

TUNE_THRESHOLDS = tuple(round(0.05 * k, 2) for k in range(1, 19))  # 0.05 .. 0.90
RAW_THRESHOLD = 0.05  # students run once at this floor; the tuned threshold filters the output
H3_CELLS = ("v150_t16.7", "v150_t33.3", "v200_t16.7", "v200_t33.3", "v250_t16.7", "v250_t33.3")
H2_CENTROID_MARGIN_MM = 1.0
H2_GAP_FRACTION = 0.5


def choose_threshold(rows: Sequence[Mapping[str, float]]) -> float:
    """Highest ``f1_at_50``; ties (to 4 decimals) go to the lower threshold."""
    if not rows:
        raise ValueError("empty threshold grid")
    best = max(rows, key=lambda r: (round(float(r["f1_at_50"]), 4), -float(r["threshold"])))
    return float(best["threshold"])


def size_rule(static_clean_f1: float, depth_val_f1: float) -> dict[str, Any]:
    """ADR-0002 §6: Small replaces Nano only if Nano's static ``val_tune`` F1 is below depth's."""
    return {
        "rule": "Small replaces Nano for both arms only if student_static (Nano) clean "
        "val_tune F1@0.5 < depth-geometric val_tune F1@0.5",
        "student_static_nano_f1": static_clean_f1,
        "depth_geometric_f1": depth_val_f1,
        "switch_to_small": bool(static_clean_f1 < depth_val_f1),
    }


class OneTimeError(RuntimeError):
    pass


def one_time_guard(marker: Path, checkpoints: Mapping[str, str]) -> None:
    """Allow ``test_eval`` scoring for exactly one frozen set of checkpoints.

    The first call writes ``marker`` with the checkpoints' SHA-256; a later call (a resumed
    run) passes only with the identical set, so a retrained or reselected checkpoint can never
    be scored on ``test_eval`` again.
    """
    want = dict(sorted(checkpoints.items()))
    if marker.exists():
        have = json.loads(marker.read_text(encoding="utf-8"))["checkpoints"]
        if have != want:
            raise OneTimeError(f"test_eval was already scored for other checkpoints: {have}")
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"checkpoints": want}, indent=1), encoding="utf-8")


def h2_verdict(student: Sequence[FrameEval], depth: Sequence[FrameEval]) -> dict[str, Any]:
    """H2 on static ``test_eval`` frames (``student_static`` vs. the depth baseline).

    Supported when all three hold:

    1. touching-part F1@0.5 is higher, with the paired scene-bootstrap 95% CI above 0;
    2. the student's isolated - touching F1 gap is at most half the depth baseline's;
    3. its vs-GT centroid p95 is not materially worse: paired difference CI95 high < 1 mm.
    """
    touch = paired_f1_comparison(student, depth, group="cluttered_touching")
    iso = paired_f1_comparison(student, depth, group="isolated")
    cen = paired_mode_comparison(student, depth, ref="gt")
    gap_s = iso["f1_a"] - touch["f1_a"]
    gap_d = iso["f1_b"] - touch["f1_b"]
    checks = {
        "touching_f1_gain_ci_above_0": bool(touch["diff"]["ci95_low"] > 0),
        "gap_at_most_half_of_depth": bool(gap_s <= H2_GAP_FRACTION * gap_d),
        "centroid_p95_not_worse_by_1mm": bool(
            cen["p95_diff_mm"]["ci95_high"] < H2_CENTROID_MARGIN_MM
        ),
    }
    return {
        "rule": "touching F1 gain CI95 > 0 AND isolated-touching gap <= 0.5 x depth's AND "
        "paired vs-GT centroid p95 difference CI95 high < 1 mm (static test_eval)",
        "verdict": "supported" if all(checks.values()) else "falsified",
        "checks": checks,
        "touching_f1": touch,
        "isolated_f1": iso,
        "gap": {"student": gap_s, "depth_geometric": gap_d},
        "centroid_vs_gt": cen,
    }


def _pooled(evals: Mapping[str, Sequence[FrameEval]], cells: Sequence[str]) -> list[FrameEval]:
    out: list[FrameEval] = []
    for c in cells:
        out += list(evals[c])
    return out


def h3_verdict(
    motion_aware: Mapping[str, Mapping[str, Sequence[FrameEval]]],
    static_arm: Mapping[str, Mapping[str, Sequence[FrameEval]]],
    *,
    cells: Sequence[str] = H3_CELLS,
) -> dict[str, Any]:
    """H3: ``student_motion_aware`` vs. ``student_static`` at 150-250 mm/s.

    ``x[mode][cell]`` are the frame evaluations of one arm. The verdict uses mode ``none``
    (no correction), pooled over the six frozen cells at 150-250 mm/s. It is supported when
    the paired F1@0.5 difference has CI95 low > 0 *and* the paired vs-GT centroid p95
    difference has CI95 high < 0. Mode ``per_row`` is reported the same way, as a secondary
    result that does not enter the verdict.
    """
    out: dict[str, Any] = {
        "rule": "mode none, pooled 150-250 mm/s cells: F1 gain CI95 low > 0 AND vs-GT centroid "
        "p95 difference CI95 high < 0 (motion_aware - static)",
        "cells": list(cells),
    }
    for mode in ("none", "per_row"):
        a, b = _pooled(motion_aware[mode], cells), _pooled(static_arm[mode], cells)
        f1 = paired_f1_comparison(a, b)
        cen = paired_mode_comparison(a, b, ref="gt")
        ok = bool(f1["diff"]["ci95_low"] > 0 and cen["p95_diff_mm"]["ci95_high"] < 0)
        out[mode] = {"f1": f1, "centroid_vs_gt": cen, "both_better": ok}
    out["verdict"] = "supported" if out["none"]["both_better"] else "falsified"
    return out
