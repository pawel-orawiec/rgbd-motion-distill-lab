"""CPU tests of the 3D centroid estimator, matching, F1/mAP, cluster bootstrap and timing math."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest

from rgbd_lab.eval import (
    FrameEval,
    aggregate,
    cluster_bootstrap,
    coco_ap,
    evaluate_frame,
    frame_counts,
    hungarian_match,
    iou_matrix,
    latency_summary,
    percentile_stat,
    robust_centroid_mm,
)

H, W = 60, 80
K = np.array([[500.0, 0, 40.0], [0, 500.0, 30.0], [0, 0, 1]])


def rect(r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    m = np.zeros((H, W), dtype=bool)
    m[r0:r1, c0:c1] = True
    return m


def plane(z: float = 500.0) -> np.ndarray:
    return np.full((H, W), z)


def test_centroid_exact_on_plane_patch() -> None:
    m = rect(10, 20, 30, 50)
    c = robust_centroid_mm(m, plane(), K)
    u, v = (30 + 49) / 2, (10 + 19) / 2
    assert np.allclose(c, [(u - 40) / 500 * 500, (v - 30) / 500 * 500, 500.0], atol=1e-9)


def test_centroid_rejects_background_bleed_and_flying_pixels() -> None:
    depth = plane(500.0)
    obj = rect(10, 30, 10, 40)
    depth[obj] = 450.0
    bleed = rect(10, 30, 10, 43)  # 3 columns of belt included by a sloppy mask
    depth[12, 12] = 1500.0  # flying pixel
    c = robust_centroid_mm(bleed, depth, K)
    assert abs(c[2] - 450.0) < 1e-9
    clean = robust_centroid_mm(obj & ~rect(12, 13, 12, 13), depth, K)
    assert np.allclose(c, clean)


def test_centroid_undefined_for_tiny_or_invalid_masks() -> None:
    depth = plane()
    depth[0:5, 0:5] = 0.0
    assert np.isnan(robust_centroid_mm(rect(0, 5, 0, 5), depth, K)).all()
    assert np.isnan(robust_centroid_mm(rect(10, 13, 10, 13), depth, K)).all()  # 9 < 20 px


def test_iou_and_hungarian_beats_greedy() -> None:
    a, b = rect(0, 10, 0, 10), rect(0, 10, 5, 15)
    iou = iou_matrix([a], [b], H * W)
    assert math.isclose(float(iou[0, 0]), 50 / 150)
    # Greedy (pred0 -> gt0 at 0.9) would leave pred1 unmatched; Hungarian maximizes total IoU.
    m = np.array([[0.9, 0.85], [0.8, 0.1]])
    assert sorted(hungarian_match(m, 0.5)) == [(0, 1), (1, 0)]
    assert hungarian_match(np.array([[0.4]]), 0.5) == []


def _frame(
    pred: list[np.ndarray],
    scores: list[float],
    gt: list[np.ndarray],
    regimes: list[str],
    ignore: Sequence[np.ndarray] = (),
    depth: np.ndarray | None = None,
    scene: str = "s1",
    frame: str = "0",
) -> FrameEval:
    depth = plane() if depth is None else depth
    cents = np.array([robust_centroid_mm(g, depth, K) for g in gt]).reshape(-1, 3)
    return evaluate_frame(
        scene=scene,
        frame=frame,
        gt_masks=gt,
        gt_regimes=regimes,
        gt_centroids_mm=cents,
        ignore_masks=list(ignore),
        pred_masks=pred,
        pred_scores=scores,
        depth_mm=depth,
        k=K,
    )


def test_perfect_prediction_scores_one_and_zero_centroid_error() -> None:
    gt = [rect(5, 20, 5, 25), rect(30, 50, 40, 70)]
    fe = _frame(gt, [0.9, 0.8], gt, ["isolated", "cluttered_touching"])
    agg = aggregate([fe])
    assert agg["f1_at_50"]["overall"]["f1"] == 1.0  # type: ignore[index]
    assert agg["map_50_95"] == pytest.approx(1.0)
    assert agg["centroid_3d"]["overall"]["max_mm"] == pytest.approx(0.0)  # type: ignore[index]
    assert agg["centroid_3d"]["overall"]["frac_le_3mm"] == 1.0  # type: ignore[index]


def test_counts_misses_background_fp_ignore_and_regime_attribution() -> None:
    g_iso, g_touch, g_thin = rect(2, 12, 2, 12), rect(20, 30, 20, 30), rect(40, 44, 60, 75)
    ignore = rect(50, 60, 0, 20)
    preds = [
        g_iso,  # TP isolated
        rect(20, 30, 20, 26),  # IoU 0.6 with touching -> TP at 0.5, not at 0.75
        rect(0, 5, 40, 60),  # background FP (no overlap)
        rect(51, 59, 2, 18),  # inside ignore region -> dropped
        rect(40, 44, 60, 64),  # overlaps thin (IoU 4/15) -> FP attributed to thin
    ]
    fe = _frame(
        preds,
        [0.9, 0.8, 0.7, 0.6, 0.5],
        [g_iso, g_touch, g_thin],
        ["isolated", "cluttered_touching", "thin_or_low_height"],
        ignore=[ignore],
    )
    c50 = frame_counts(fe, 0.5)
    assert (c50["overall"].tp, c50["overall"].fp, c50["overall"].fn) == (2, 2, 1)
    assert c50["background"].fp == 1
    assert (c50["thin_or_low_height"].fp, c50["thin_or_low_height"].fn) == (1, 1)
    c75 = frame_counts(fe, 0.75)
    assert (c75["overall"].tp, c75["cluttered_touching"].fn) == (1, 1)
    agg = aggregate([fe])
    assert agg["f1_at_50"]["overall"]["f1"] == pytest.approx(4 / 7)  # type: ignore[index]
    assert agg["f1_at_50"]["background_fp"] == 1  # type: ignore[index]
    # Touching TP mask is shifted by 2 columns in centroid -> nonzero error, isolated is exact.
    errs = fe.centroid_err_mm
    assert errs[0] == pytest.approx(0.0) and errs[1] > 0 and math.isnan(errs[2])


def test_coco_ap_hand_computed() -> None:
    gt = [rect(0, 10, 0, 10), rect(20, 30, 20, 30)]
    preds = [rect(0, 10, 0, 10), rect(40, 50, 40, 50), rect(20, 30, 20, 30)]
    fe = _frame(preds, [0.9, 0.8, 0.7], gt, ["isolated", "isolated"])
    # Ranked: TP (P=1, R=.5), FP (P=.5), TP (P=2/3, R=1). Envelope: 1 for R<=.5, 2/3 above.
    expected = (51 * 1.0 + 50 * (2 / 3)) / 101
    assert coco_ap([fe], 0.5) == pytest.approx(expected)


def test_cluster_bootstrap_properties() -> None:
    vals = np.array([1.0, 1.0, 2.0, 2.0, 10.0, 10.0])
    clusters = ["a", "a", "b", "b", "c", "c"]
    r1 = cluster_bootstrap(vals, clusters, percentile_stat(95), seed=1, n_boot=500)
    r2 = cluster_bootstrap(vals, clusters, percentile_stat(95), seed=1, n_boot=500)
    assert r1 == r2 and r1["n_clusters"] == 3
    assert r1["ci95_low"] <= r1["point"] <= r1["ucb95"] <= r1["ci95_high"]
    const = cluster_bootstrap([3.0] * 4, ["a", "b", "c", "d"], percentile_stat(50), n_boot=200)
    assert const["ci95_low"] == const["ci95_high"] == 3.0
    with pytest.raises(ValueError):
        cluster_bootstrap([1.0], ["a", "b"], percentile_stat(50))


def test_latency_summary() -> None:
    t = [5.0] * 190 + [20.0] * 8 + [40.0, 50.0]
    s = latency_summary(t, warmup=20, peak_vram_gib=1.5)
    assert s["n_timed"] == 200 and s["rule1_compliant"] is True
    assert s["p50_ms"] == 5.0 and s["max_ms"] == 50.0
    assert s["miss_rate_10ms"] == pytest.approx(10 / 200)
    assert s["miss_rate_33ms"] == pytest.approx(2 / 200)
    assert latency_summary(t[:50], warmup=5)["rule1_compliant"] is False
