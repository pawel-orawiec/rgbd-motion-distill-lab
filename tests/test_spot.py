"""CPU tests of the R4 spot reproducibility comparison on synthetic per-frame files."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rgbd_lab import spot
from rgbd_lab.eval.metrics import FrameEval

N = 72


def _fe(i: int, shift: float, hit: bool = True) -> dict[str, Any]:
    pairs = [(0, 0), (1, 1)] if hit else [(0, 0)]
    vecs = [[1.0 + shift, 0.0, 0.0], [0.5 + shift, 0.0, 0.0]]
    fe = FrameEval(
        scene=f"{i % 4:06d}",
        frame=f"{i % 4:06d}/{i:06d}",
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
    return fe.to_dict()


def _line(
    i: int,
    e2e: dict[str, float],
    shift: dict[str, float] | None = None,
    miss: set[str] | None = None,
) -> dict[str, Any]:
    shift, miss = shift or {}, miss or set()
    names = [*spot.VARIANTS, f"{spot.KERNEL_VARIANT}+torch_prep"]
    hit = {n: not (n in miss and i % 3 == 0) for n in names}
    return {
        "frame": f"{i % 4:06d}/{i:06d}",
        "scene": f"{i % 4:06d}",
        "evals": {
            n: {c: _fe(i, shift.get(n, 0.0), hit[n]) for c in spot.CONDITIONS} for n in names
        },
        "ms": {
            c: {v: {"e2e": e2e[v] + 0.01 * (i % 5)} for v in spot.VARIANTS} for c in spot.CONDITIONS
        },
    }


BASE = {"fp32_vendor": 11.0, "bf16_compile": 9.5}


def _reference(tmp_path: Path) -> dict[str, Any]:
    run4 = tmp_path / "run4.jsonl"
    run4.write_text("".join(json.dumps(_line(i, BASE)) + "\n" for i in range(N)))
    return spot.build_reference(run4)


def test_identical_rerun_reproduces(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    assert ref["run4"]["n_timed"] == N * 3 and len(ref["frames"]) == N
    out = spot.compare(ref, [_line(i, BASE) for i in range(N)])
    assert out["reproduced"] and out["kernel_check"]["passes"]


def test_slower_rerun_misses_latency_only(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    slow = {"fp32_vendor": 11.0, "bf16_compile": 9.5 * 1.15}
    out = spot.compare(ref, [_line(i, slow) for i in range(N)])
    assert out["parts"] == {"f1": True, "drift": True, "e2e_p99": False, "rule1_timed_frames": True}
    assert not out["reproduced"]


def test_f1_change_and_drift_are_caught(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    out = spot.compare(ref, [_line(i, BASE, miss={"bf16_compile"}) for i in range(N)])
    assert not out["parts"]["f1"]
    out = spot.compare(ref, [_line(i, BASE, shift={"bf16_compile": 0.5}) for i in range(N)])
    assert not out["parts"]["drift"]


def test_kernel_check_fails_on_torch_prep_drift(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    torch_name = f"{spot.KERNEL_VARIANT}+torch_prep"
    out = spot.compare(ref, [_line(i, BASE, shift={torch_name: 0.2}) for i in range(N)])
    assert out["reproduced"] and not out["kernel_check"]["passes"]


def test_frames_must_match(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    with pytest.raises(ValueError, match="reference frames"):
        spot.compare(ref, [_line(i, BASE) for i in range(N - 1)])


def test_merge_workers(tmp_path: Path) -> None:
    lines = [_line(i, BASE) for i in range(4)]
    for v in spot.VARIANTS:
        keep = {v} | ({f"{v}+torch_prep"} if v == spot.KERNEL_VARIANT else set())
        with open(tmp_path / f"val_tune_{v}.jsonl", "w") as fh:
            for ln in lines:
                part = {
                    "frame": ln["frame"],
                    "scene": ln["scene"],
                    "evals": {k: e for k, e in ln["evals"].items() if k in keep},
                    "ms": {c: {v: ms[v]} for c, ms in ln["ms"].items()},
                }
                fh.write(json.dumps(part) + "\n")
    assert spot.merge_workers(tmp_path) == lines


def test_latency_by_stage_is_diagnostic(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    lines = [_line(i, BASE) for i in range(N)]
    out = spot.compare(ref, lines, run4_lines=lines)
    lat = out["latency_by_stage"]
    assert lat["spot"] == lat["run4"]
    assert lat["spot"]["bf16_compile"]["e2e"]["p50"] > 9.4
    assert lat["spot"]["fp32_vendor"]["e2e_over_10ms_fraction"] == 1.0
    assert out["reproduced"]
