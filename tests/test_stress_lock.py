"""Integrity of the frozen motion-stress lockfile (pinned hashes, seed re-derivation, geometry)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import pytest

from rgbd_lab.data.bop import sha256_file
from rgbd_lab.data.stress import (
    STATIC_CELL,
    StressLockError,
    build_stress_lock,
    frame_seed,
    motion_params,
    normal,
    uniform,
    validate_stress_lock,
)

FROZEN = Path(__file__).resolve().parents[1] / "benchmarks" / "frozen"
STRESS = FROZEN / "motion-stress-v1.lock.json"
EVAL = FROZEN / "rgbd-eval-v1.lock.json"


@pytest.fixture(scope="module")
def eval_lock() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(EVAL.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def stress() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(STRESS.read_text(encoding="utf-8"))
    return data


def test_file_checksum_pinned() -> None:
    expected = (FROZEN / (STRESS.name + ".sha256")).read_text(encoding="utf-8").split()[0]
    assert sha256_file(STRESS) == expected


def test_rederives_from_eval_lock(stress: dict[str, Any], eval_lock: dict[str, Any]) -> None:
    validate_stress_lock(stress, eval_lock)


def test_rejects_tampering(stress: dict[str, Any], eval_lock: dict[str, Any]) -> None:
    bad = json.loads(json.dumps(stress))
    bad["frames"]["test_eval"][0]["cells"][1]["est"]["tau_dc_s"] += 1e-6
    with pytest.raises(StressLockError):
        validate_stress_lock(bad, eval_lock)
    other = dict(eval_lock, content_sha256="0" * 64)
    with pytest.raises(StressLockError):
        validate_stress_lock(stress, other)


def test_covers_frozen_frames_exactly(stress: dict[str, Any], eval_lock: dict[str, Any]) -> None:
    assert set(stress["frames"]) == {"val_tune", "test_eval"}
    for split, frames in stress["frames"].items():
        ref = [(f["scene"], f["im_id"]) for f in eval_lock["splits"][split]["frames"]]
        assert [(f["scene"], f["im_id"]) for f in frames] == ref
    assert "train_distill" not in stress["frames"]


def test_cells_are_the_spec_matrix(stress: dict[str, Any]) -> None:
    cells = {c["cell_id"]: c for c in stress["cells"]}
    assert cells[STATIC_CELL]["speed_mm_s"] == 0.0
    moving = [c for c in cells.values() if c["speed_mm_s"] > 0]
    assert sorted({c["speed_mm_s"] for c in moving}) == [100.0, 150.0, 200.0, 250.0]
    assert sorted({round(c["tau_dc_s"] * 1000, 1) for c in moving}) == [16.7, 33.3]
    assert len(moving) == 8
    cfg = stress["config"]
    assert (cfg["t_ro_s"], cfg["t_exp_s"]) == (0.025, 0.005)
    assert (cfg["sigma_tau_s"], cfg["sigma_t_ro_s"], cfg["sigma_speed_rel"]) == (
        0.001,
        0.0005,
        0.02,
    )


def test_seeds_unique_and_draws_well_behaved(stress: dict[str, Any]) -> None:
    seeds = [c["seed"] for fs in stress["frames"].values() for f in fs for c in f["cells"]]
    assert len(seeds) == len(set(seeds))
    yaws = [f["yaw_deg"] for fs in stress["frames"].values() for f in fs]
    assert max(abs(y) for y in yaws) <= 15.0
    assert abs(mean(yaws)) < 1.0
    res = [
        (c["est"]["tau_dc_s"] - cell["tau_dc_s"]) * 1000
        for f in stress["frames"]["test_eval"]
        for c, cell in zip(f["cells"], stress["cells"], strict=True)
    ]
    assert abs(mean(res)) < 0.05 and 0.95 < stdev(res) < 1.05


def test_belt_lies_in_support_plane(stress: dict[str, Any], eval_lock: dict[str, Any]) -> None:
    planes = {
        (f["scene"], f["im_id"]): f["support_plane"]
        for s in ("val_tune", "test_eval")
        for f in eval_lock["splits"][s]["frames"]
    }
    for f in stress["frames"]["test_eval"]:
        n = planes[(f["scene"], f["im_id"])][:3]
        d = f["belt_dir"]
        assert math.isclose(math.hypot(*d), 1.0, abs_tol=1e-12)
        assert abs(sum(a * b for a, b in zip(n, d, strict=True))) < 1e-9
        assert d[0] > 0.8  # within ±15° yaw of image +u, plane tilt ≤ 35°


def test_motion_params_true_vs_estimated(stress: dict[str, Any]) -> None:
    f = stress["frames"]["test_eval"][3]
    true = motion_params(stress, f, "v250_t33.3", estimated=False)
    est = motion_params(stress, f, "v250_t33.3", estimated=True)
    assert true.speed_mm_s == 250.0 and true.tau_dc_s == pytest.approx(1 / 30)
    assert true.belt_dir == est.belt_dir
    assert est.speed_mm_s != true.speed_mm_s and abs(est.speed_mm_s / 250.0 - 1) < 0.1
    static = motion_params(stress, f, STATIC_CELL, estimated=True)
    assert static.speed_mm_s == 0.0


def test_draw_primitives() -> None:
    s = frame_seed("abc", 4, 0, "v100_t16.7")
    assert len(s) == 16 and int(s, 16) >= 0
    assert s != frame_seed("abc", 4, 0, "v100_t33.3")
    us = [uniform(s, k) for k in range(2000)]
    assert all(0.0 < u < 1.0 for u in us) and abs(mean(us) - 0.5) < 0.02
    zs = [normal(s, k) for k in range(2000)]
    assert abs(mean(zs)) < 0.07 and 0.93 < stdev(zs) < 1.07


def test_build_is_deterministic(eval_lock: dict[str, Any]) -> None:
    a = build_stress_lock(eval_lock, eval_lock_file="x")
    b = build_stress_lock(eval_lock, eval_lock_file="x")
    assert a["content_sha256"] == b["content_sha256"]
