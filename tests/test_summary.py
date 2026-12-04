"""CPU test of the programmatic R0 summary generator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rgbd_lab.eval import aggregate, evaluate_frame, latency_summary, robust_centroid_mm
from rgbd_lab.summary import build_r0_summary, render_r0_markdown

H, W = 60, 80
K = np.array([[500.0, 0, 40.0], [0, 500.0, 30.0], [0, 0, 1]])


def _rect(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    m = np.zeros((H, W), dtype=bool)
    m[r0:r1, c0:c1] = True
    return m


def _record(method: str, shift: int, lock_sha: str = "abc") -> dict[str, object]:
    depth = np.full((H, W), 500.0)
    gts = [_rect(5, 25, 5, 30), _rect(30, 55, 40, 75)]
    cents = np.stack([robust_centroid_mm(g, depth, K) for g in gts])
    preds = [np.roll(g, shift, axis=1) for g in gts]
    frames = [
        evaluate_frame(
            scene=f"{s:06d}",
            frame=f"{s:06d}/000000",
            gt_masks=gts,
            gt_regimes=["isolated", "cluttered_touching"],
            gt_centroids_mm=cents,
            ignore_masks=[],
            pred_masks=preds,
            pred_scores=[0.9, 0.8],
            depth_mm=depth,
            k=K,
        )
        for s in range(3)
    ]
    return {
        "method": method,
        "uses_gt_at_inference": method.startswith("oracle"),
        "provenance": {"platform": "colab_l4_sm89", "gpu_name": "NVIDIA L4", "git_commit": "x"},
        "lock_content_sha256": lock_sha,
        "metrics": aggregate(frames),
        "latency": latency_summary([5.0] * 200, warmup=20, peak_vram_gib=1.0),
        "timing_scope": "test",
    }


def test_summary_from_evidence(tmp_path: Path) -> None:
    art = tmp_path / "artifacts" / "r0"
    art.mkdir(parents=True)
    for m, sh in (("oracle_sam2_gt_box_prompted", 0), ("depth_geometric", 2)):
        (art / f"baseline_{m}.json").write_text(json.dumps(_record(m, sh)))
    s = build_r0_summary(art, tmp_path)
    assert [r["method"] for r in s["methods"]] == ["depth_geometric", "oracle_sam2_gt_box_prompted"]
    oracle = s["methods"][1]["groups"]["overall"]
    assert oracle["f1_at_50"] == pytest.approx(1.0)
    assert oracle["centroid_p95_mm"] == pytest.approx(0.0, abs=1e-9)
    depth = s["methods"][0]["groups"]["overall"]
    # a 2-px shift at Z = 500 mm, f = 500 px moves the centroid by exactly 2 mm in X
    assert depth["centroid_p50_mm"] == pytest.approx(2.0, abs=1e-9)
    assert all(src["file"].startswith("artifacts/r0/baseline_") for src in s["sources"])
    md = render_r0_markdown(s)
    assert "**yes (oracle)**" in md and "`depth_geometric`" in md


def test_summary_rejects_mixed_lockfiles(tmp_path: Path) -> None:
    art = tmp_path / "a"
    art.mkdir()
    (art / "baseline_a.json").write_text(json.dumps(_record("depth_geometric", 0, "l1")))
    (art / "baseline_b.json").write_text(json.dumps(_record("sam2_depth_prompted", 0, "l2")))
    with pytest.raises(ValueError, match="different lockfiles"):
        build_r0_summary(art, tmp_path)
