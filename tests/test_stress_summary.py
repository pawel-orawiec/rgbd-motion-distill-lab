"""R1 summary generator on synthetic stress reports (CPU only)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rgbd_lab.eval.metrics import FrameEval
from rgbd_lab.stress.report import method_report
from rgbd_lab.stress.summary import build_r1_summary, render_r1_markdown

MODES_SHIFT_MM = {"none": 9.0, "frame": 4.0, "per_row": 1.0, "oracle_per_row": 0.5}


def _fe(frame: str, scene: str, shift: float) -> dict[str, object]:
    vecs = [[1.0, shift, 0.0], [0.5, shift, 0.0]]
    return FrameEval(
        scene=scene,
        frame=frame,
        n_gt=2,
        n_pred=2,
        gt_regimes=["isolated", "cluttered_touching"],
        scores=[0.9, 0.8],
        iou=np.array([[0.9, 0.0], [0.0, 0.8]]),
        ignore_ioa=[0.0, 0.0],
        matches={0.5: [(0, 0), (1, 1)], 0.75: [(0, 0), (1, 1)]},
        centroid_err_mm=[math.hypot(*v) for v in vecs],
        centroid_err_vec_mm=vecs,
    ).to_dict()


def _line(i: int) -> dict[str, object]:
    frame, scene = f"{i % 4:06d}/{i:06d}", f"{i % 4:06d}"
    cells: dict[str, dict[str, object]] = {"v000": {"static": _fe(frame, scene, 0.0)}}
    for cell, scale in (("v100_t16.7", 0.4), ("v250_t33.3", 1.0)):
        cells[cell] = {m: _fe(frame, scene, s * scale) for m, s in MODES_SHIFT_MM.items()}
    return {"frame": frame, "scene": scene, "evals": {"sam": cells}}


LOCKS = {"lock_content_sha256": "a" * 64, "stress_lock_content_sha256": "b" * 64}
PROV = {"platform": "colab_l4_sm89", "gpu_name": "NVIDIA L4"}
LAT = {
    "n_timed": 3,
    "p50_ms": 1.0,
    "p95_ms": 2.0,
    "p99_ms": 2.5,
    "max_ms": 3.0,
    "miss_rate_33ms": 0.0,
    "miss_rate_10ms": 0.0,
    "peak_vram_gib": 0.5,
}


def _write(art: Path, name: str, rec: dict[str, object]) -> None:
    (art / name).write_text(json.dumps(rec))


def _setup(tmp_path: Path) -> Path:
    art = tmp_path / "artifacts" / "r1"
    art.mkdir(parents=True)
    rep = method_report([_line(i) for i in range(12)], "sam")
    _write(art, "stress_sam.json", {**rep, **LOCKS, "provenance_sweep": PROV})
    _write(
        art,
        "stress_depth_geometric.json",
        {
            **LOCKS,
            "provenance_sweep": PROV,
            "method": "depth_geometric",
            "motion_immune": True,
            "note": "depth only",
            "static": rep["static"],
        },
    )
    _write(
        art,
        "stress_timing.json",
        {**LOCKS, "provenance_sweep": PROV, "platform": "colab_l4_sm89", "unwarp_per_row": LAT},
    )
    edge = {**rep, **LOCKS, "provenance": PROV, "candidate": "cand", "latency": LAT}
    edge["model"] = {"family": "X", "threshold": 0.3}
    _write(art, "edge_cand.json", edge)
    _write(art, "edge_tuning_val.json", {"split": "val_tune"})
    return tmp_path


def test_r1_summary_builds_and_renders(tmp_path: Path) -> None:
    root = _setup(tmp_path)
    s = build_r1_summary(root / "artifacts" / "r1", root)
    assert list(s["methods"]) == ["depth_geometric", "sam"]
    assert s["methods"]["depth_geometric"]["h1"] is None
    assert s["methods"]["sam"]["h1"]["motion"]["verdict"] == "supported"
    fast = s["methods"]["sam"]["cells"]["v250_t33.3"]
    assert list(fast) == ["none", "frame", "per_row", "oracle_per_row"]
    assert fast["none"]["motion_only"]["p50_mm"] == pytest.approx(9.0)
    assert [e["candidate"] for e in s["edge_candidates"]] == ["cand"]
    assert {src["file"] for src in s["sources"]} == {
        "artifacts/r1/stress_sam.json",
        "artifacts/r1/stress_depth_geometric.json",
        "artifacts/r1/stress_timing.json",
        "artifacts/r1/edge_cand.json",
    }
    md = render_r1_markdown(s)
    assert "do not edit" in md and "**supported**" in md and "`cand`" in md
    assert "Motion-immune control" in md


def test_r1_summary_rejects_mixed_locks(tmp_path: Path) -> None:
    root = _setup(tmp_path)
    p = root / "artifacts" / "r1" / "edge_cand.json"
    rec = json.loads(p.read_text())
    rec["stress_lock_content_sha256"] = "c" * 64
    p.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="mixed lockfiles"):
        build_r1_summary(root / "artifacts" / "r1", root)


def test_r1_summary_sampling_section(tmp_path: Path) -> None:
    root = _setup(tmp_path)
    blk = {"n": 4, "p50_mm": 0.1, "p95_mm": 0.5, "p95_bootstrap": {"ucb95": 0.7}, "max_mm": 1.0}
    var = {"f1_at_50": {"overall": {"f1": 0.8}}, "centroid_vs_gt": {"overall": blk}}
    var["motion_only"] = {"overall": blk}
    diff = {"p95_diff_mm": {"point": 0.1, "ci95_low": -0.2, "ci95_high": 0.3}, "n_paired": 4}
    rec = {
        "split": "val_tune",
        "n_frames": 2,
        "provenance": PROV,
        "cells": {
            "v150_t16.7": {
                "variants": {"per_row_bilinear": var, "per_row_nearest": var},
                "nearest_minus_bilinear": {"motion": diff, "gt": diff},
            }
        },
    }
    _write(root / "artifacts" / "r1", "sampling_check_val.json", rec)
    s = build_r1_summary(root / "artifacts" / "r1", root)
    samp = s["sampling_check_val"]
    assert samp["cells"]["v150_t16.7"]["n_paired"] == 4
    assert (
        samp["cells"]["v150_t16.7"]["variants"]["per_row_nearest"]["motion_only"]["p95_ucb95_mm"]
        == 0.7
    )
    assert "artifacts/r1/sampling_check_val.json" in {src["file"] for src in s["sources"]}
    md = render_r1_markdown(s)
    assert "Warp-sampling check on `val_tune`" in md and "0.10 [-0.20, 0.30]" in md
