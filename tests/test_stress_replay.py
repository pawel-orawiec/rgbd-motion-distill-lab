"""Stress replay (synthesis + fusion modes) and stress metrics on synthetic data, CPU only."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rgbd_lab.eval.bootstrap import paired_cluster_bootstrap, percentile_stat
from rgbd_lab.eval.metrics import FrameEval
from rgbd_lab.physics.camera import Camera
from rgbd_lab.physics.motion import MotionParams
from rgbd_lab.stress.metrics import (
    h1_verdict,
    motion_centroid_summary,
    motion_induced_errors,
    paired_mode_comparison,
)
from rgbd_lab.stress.replay import fuse_rgb, moving_rgb

CAM = Camera(fx=500.0, fy=500.0, cx=39.5, cy=29.5, width=80, height=60)
DEPTH = np.full((60, 80), 500.0, dtype=np.float32)


def _texture() -> np.ndarray:
    v, u = np.mgrid[0:60, 0:80].astype(np.float64)
    img = np.stack(
        [
            127 + 100 * np.sin(u / 7.0),
            127 + 100 * np.cos(v / 6.0),
            127 + 60 * np.sin((u + v) / 9.0),
        ],
        axis=-1,
    )
    return np.round(img).astype(np.uint8)


TRUE = MotionParams(speed_mm_s=250.0, tau_dc_s=1 / 30, t_ro_s=0.025, t_exp_s=0.0)


def _err(a: np.ndarray, b: np.ndarray, m: int = 16) -> float:
    return float(np.abs(a.astype(float) - b.astype(float))[m:-m, m:-m].mean())


def test_static_cell_is_identity() -> None:
    rgb = _texture()
    still = MotionParams(speed_mm_s=0.0, tau_dc_s=1 / 60, t_ro_s=0.025, t_exp_s=0.005)
    out = moving_rgb(rgb, DEPTH, CAM, still)
    assert out is rgb
    assert fuse_rgb(out, DEPTH, CAM, mode="per_row", estimated=still, true_params=still) is out


def test_compensation_ordering_on_a_plane() -> None:
    rgb = _texture()
    mov = moving_rgb(rgb, DEPTH, CAM, TRUE)
    est = MotionParams(speed_mm_s=250.0, tau_dc_s=1 / 30 + 0.001, t_ro_s=0.025, t_exp_s=0.0)
    err = {
        mode: _err(fuse_rgb(mov, DEPTH, CAM, mode=mode, estimated=est, true_params=TRUE), rgb)
        for mode in ("none", "frame", "per_row", "oracle_per_row")
    }
    # Shift is fx * v * t / Z = 500 * 250 * (1/30) / 500 ≈ 8.3 px: uncompensated is far off.
    assert err["none"] > 20.0
    assert err["oracle_per_row"] < 2.0  # two bilinear resamplings, no blur
    assert err["oracle_per_row"] <= err["per_row"] < err["frame"] < err["none"]


def test_exposure_blur_is_applied() -> None:
    rgb = _texture()
    blur = MotionParams(speed_mm_s=250.0, tau_dc_s=1 / 30, t_ro_s=0.025, t_exp_s=0.005)
    sharp = fuse_rgb(
        moving_rgb(rgb, DEPTH, CAM, TRUE),
        DEPTH,
        CAM,
        mode="oracle_per_row",
        estimated=TRUE,
        true_params=TRUE,
    )
    blurred = fuse_rgb(
        moving_rgb(rgb, DEPTH, CAM, blur),
        DEPTH,
        CAM,
        mode="oracle_per_row",
        estimated=blur,
        true_params=blur,
    )
    # Compensation removes the skew but not the 1.25 px blur along u.
    assert _err(blurred, rgb) > _err(sharp, rgb)


def _fe(frame: str, vecs: list[list[float]], scene: str = "000004") -> FrameEval:
    errs = [math.hypot(*v) if all(np.isfinite(v)) else float("nan") for v in vecs]
    n = len(vecs)
    return FrameEval(
        scene=scene,
        frame=frame,
        n_gt=n,
        n_pred=n,
        gt_regimes=["isolated"] * n,
        scores=[1.0] * n,
        iou=np.eye(n),
        ignore_ioa=[0.0] * n,
        matches={0.5: [(i, i) for i in range(n)]},
        centroid_err_mm=errs,
        centroid_err_vec_mm=vecs,
    )


def test_motion_induced_error_removes_static_bias() -> None:
    nan = float("nan")
    static = _fe("a", [[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [nan, nan, nan]])
    moving = _fe("a", [[3.0, 4.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    got = motion_induced_errors(static, moving)
    assert got[0] == pytest.approx(4.0) and got[1] == 0.0 and math.isnan(got[2])
    with pytest.raises(ValueError):
        motion_induced_errors(static, _fe("b", [[0.0, 0.0, 0.0]] * 3))
    summ = motion_centroid_summary([static], [moving])
    assert summ["overall"]["n"] == 2 and summ["n_pairs_undefined"] == 1
    assert summ["overall"]["max_mm"] == pytest.approx(4.0)


def test_paired_bootstrap_exact_shift() -> None:
    rng = np.random.default_rng(1)
    b = rng.gamma(2.0, 2.0, size=300)
    clusters = [f"s{i % 7}" for i in range(300)]
    out = paired_cluster_bootstrap(b + 1.5, b, clusters, lambda x: float(x.mean()))
    assert out["point"] == pytest.approx(1.5)
    assert out["ci95_low"] == pytest.approx(1.5) and out["ci95_high"] == pytest.approx(1.5)
    p95 = paired_cluster_bootstrap(b, b, clusters, percentile_stat(95))
    assert p95["point"] == 0.0 and p95["ci95_low"] == 0.0 == p95["ci95_high"]
    with pytest.raises(ValueError):
        paired_cluster_bootstrap(b, b[:-1], clusters, percentile_stat(95))


def test_paired_mode_comparison_motion_reference() -> None:
    static = [_fe(f"f{i}", [[1.0, 0.0, 0.0]] * 4, scene=f"s{i % 3}") for i in range(9)]
    worse = [_fe(f"f{i}", [[1.0, 6.0, 0.0]] * 4, scene=f"s{i % 3}") for i in range(9)]
    better = [_fe(f"f{i}", [[1.0, 1.0, 0.0]] * 4, scene=f"s{i % 3}") for i in range(9)]
    cmp_ = paired_mode_comparison(better, worse, ref="motion", static=static)
    assert cmp_["n_paired"] == 36
    assert cmp_["mean_diff_mm"]["point"] == pytest.approx(-5.0)
    assert cmp_["p95_diff_mm"]["ci95_high"] == pytest.approx(-5.0)
    gt = paired_mode_comparison(better, worse, ref="gt")
    assert gt["mean_diff_mm"]["point"] == pytest.approx(math.sqrt(2) - math.sqrt(37))


def _block(p95: float, ucb: float) -> dict[str, object]:
    return {"p95_mm": p95, "p95_bootstrap": {"ucb95": ucb}}


def test_h1_verdict_rule() -> None:
    good = {
        "v100_t16.7": {"none": _block(5.0, 6.0), "per_row": _block(2.0, 2.5)},
        "v250_t33.3": {"none": _block(12.0, 14.0), "per_row": _block(2.2, 2.9)},
    }
    assert h1_verdict(good)["verdict"] == "supported"
    bad = dict(good, **{"v250_t33.3": {"none": _block(12.0, 14.0), "per_row": _block(2.5, 3.0)}})
    v = h1_verdict(bad)
    assert v["verdict"] == "falsified" and v["failing_cells"]["not_restored"] == ["v250_t33.3"]
    flat = dict(good, **{"v100_t16.7": {"none": _block(2.9, 3.5), "per_row": _block(1, 1.5)}})
    assert h1_verdict(flat)["failing_cells"]["no_inflation"] == ["v100_t16.7"]
    assert h1_verdict({})["verdict"] == "falsified"


def test_frame_eval_json_round_trip() -> None:
    import json

    nan = float("nan")
    fe = _fe("f", [[1.0, 2.0, 0.5], [nan, nan, nan]])
    back = FrameEval.from_dict(json.loads(json.dumps(fe.to_dict())))
    assert back.matches == fe.matches and back.iou.shape == (2, 2)
    assert back.centroid_err_mm[0] == fe.centroid_err_mm[0] and math.isnan(back.centroid_err_mm[1])
    empty = FrameEval("s", "e", 0, 0, [], [], np.zeros((0, 0)), [], {0.5: []}, [], [])
    assert FrameEval.from_dict(json.loads(json.dumps(empty.to_dict()))).iou.shape == (0, 0)
