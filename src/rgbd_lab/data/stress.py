"""Frozen conveyor-motion stress matrix ``motion-stress-v1.lock.json`` (Gate R1).

Every random quantity of a stress run is fixed here *before* any motion run, per frame and per
cell, and derived only from SHA-256 (no RNG library), so CPU tests can re-derive it exactly on
any platform:

* ``seed(frame, cell) = SHA-256(eval_lock_content_sha256 | scene | im_id | cell_id)[:16 hex]``
* the belt yaw of a frame (uniform in ``±yaw_max_deg``) uses ``cell_id = "yaw"``;
* the calibration the compensator is given (Gaussian residuals around the true timing and
  speed) uses standard-normal draws ``Φ⁻¹(u_k)``, ``u_k`` from ``SHA-256(seed | k)``.

The belt moves in each frame's GT support plane, along the image ``+u`` axis rotated by the
yaw and projected onto the plane. Depth is the recorded sensor depth (real noise, no added
synthetic noise).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from statistics import NormalDist
from typing import Any

from rgbd_lab.data.bop import sha256_json
from rgbd_lab.physics.motion import MotionParams, belt_dir_on_plane

SCHEMA = "rgbd-motion-stress-lock/v1"
STRESS_SPLITS = ("val_tune", "test_eval")
STATIC_CELL = "v000"
_U_DIGITS = 13  # hex digits per uniform draw (52 bits, exact in a float64)
_U_SCALE = 2.0 ** (4 * _U_DIGITS)


class StressLockError(ValueError):
    """The stress lockfile does not match its eval lockfile or its own derivation."""


@dataclass(frozen=True)
class StressCell:
    """One belt-speed × depth-vs-colour-offset condition."""

    cell_id: str
    speed_mm_s: float
    tau_dc_s: float


@dataclass(frozen=True)
class StressConfig:
    """Factor levels and calibration residuals of the stress matrix (mm, s)."""

    speeds_mm_s: tuple[float, ...] = (100.0, 150.0, 200.0, 250.0)
    tau_dc_s: tuple[float, ...] = (1.0 / 60.0, 1.0 / 30.0)  # 16.7 ms nominal, 33.3 ms worst case
    t_ro_s: float = 0.025
    t_exp_s: float = 0.005
    blur_max_step_px: float = 0.5  # sub-exposure spacing of the blur average
    yaw_max_deg: float = 15.0
    sigma_tau_s: float = 0.001
    sigma_t_ro_s: float = 0.0005
    sigma_speed_rel: float = 0.02
    depth_noise: str = "as_recorded"
    splits: tuple[str, ...] = field(default=STRESS_SPLITS)

    def cells(self) -> list[StressCell]:
        """The static cell first, then every moving speed × offset in a fixed order."""
        out = [StressCell(STATIC_CELL, 0.0, self.tau_dc_s[0])]
        for v in self.speeds_mm_s:
            for tau in self.tau_dc_s:
                out.append(StressCell(f"v{round(v):03d}_t{tau * 1000:.1f}", v, tau))
        return out


DEFAULT_STRESS = StressConfig()


def frame_seed(eval_sha: str, scene: int, im_id: int, cell_id: str) -> str:
    """64-bit seed (16 hex digits) of one frame × cell."""
    return hashlib.sha256(f"{eval_sha}|{scene}|{im_id}|{cell_id}".encode()).hexdigest()[:16]


def uniform(seed: str, k: int) -> float:
    """The ``k``-th uniform draw in the open interval (0, 1) of a seed."""
    h = hashlib.sha256(f"{seed}|{k}".encode()).hexdigest()[:_U_DIGITS]
    return (int(h, 16) + 0.5) / _U_SCALE


def normal(seed: str, k: int) -> float:
    """The ``k``-th standard-normal draw of a seed (inverse CDF of :func:`uniform`)."""
    return float(NormalDist().inv_cdf(uniform(seed, k)))


def frame_yaw_deg(eval_sha: str, scene: int, im_id: int, cfg: StressConfig) -> float:
    return cfg.yaw_max_deg * (2.0 * uniform(frame_seed(eval_sha, scene, im_id, "yaw"), 0) - 1.0)


def frame_belt_dir(plane: Sequence[float], yaw_deg: float) -> tuple[float, float, float]:
    """Unit belt direction in the support plane, closest to image ``+u`` rotated by ``yaw``."""
    a = math.radians(yaw_deg)
    return belt_dir_on_plane(
        (float(plane[0]), float(plane[1]), float(plane[2])), (math.cos(a), math.sin(a), 0.0)
    )


def estimated_calibration(seed: str, cell: StressCell, cfg: StressConfig) -> dict[str, float]:
    """The (imperfect) timing and speed calibration handed to the compensator."""
    return {
        "tau_dc_s": cell.tau_dc_s + cfg.sigma_tau_s * normal(seed, 0),
        "t_ro_s": cfg.t_ro_s + cfg.sigma_t_ro_s * normal(seed, 1),
        "speed_mm_s": cell.speed_mm_s * (1.0 + cfg.sigma_speed_rel * normal(seed, 2)),
    }


def _frame_entry(
    eval_sha: str, frame: Mapping[str, Any], cells: Sequence[StressCell], cfg: StressConfig
) -> dict[str, Any]:
    scene, im_id = int(frame["scene"]), int(frame["im_id"])
    yaw = frame_yaw_deg(eval_sha, scene, im_id, cfg)
    entry_cells = []
    for c in cells:
        seed = frame_seed(eval_sha, scene, im_id, c.cell_id)
        entry_cells.append(
            {"cell": c.cell_id, "seed": seed, "est": estimated_calibration(seed, c, cfg)}
        )
    return {
        "scene": scene,
        "im_id": im_id,
        "yaw_deg": yaw,
        "belt_dir": list(frame_belt_dir(frame["support_plane"], yaw)),
        "cells": entry_cells,
    }


def _config_dict(cfg: StressConfig) -> dict[str, Any]:
    d = asdict(cfg)
    return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}


def build_stress_lock(
    eval_lock: Mapping[str, Any], cfg: StressConfig = DEFAULT_STRESS, *, eval_lock_file: str
) -> dict[str, Any]:
    """Derive the full stress lockfile from the frozen eval lockfile."""
    eval_sha = str(eval_lock["content_sha256"])
    cells = cfg.cells()
    frames = {
        split: [_frame_entry(eval_sha, f, cells, cfg) for f in eval_lock["splits"][split]["frames"]]
        for split in cfg.splits
    }
    body: dict[str, Any] = {
        "eval_lock": {"file": eval_lock_file, "content_sha256": eval_sha},
        "config": _config_dict(cfg),
        "cells": [asdict(c) for c in cells],
        "frames": frames,
    }
    return {
        "schema": SCHEMA,
        "seed_rule": (
            "seed = sha256(eval_content_sha256|scene|im_id|cell_id)[:16]; yaw uses cell_id 'yaw'; "
            "u_k = (int(sha256(seed|k)[:13], 16) + 0.5) / 16**13; normal draw = Phi^-1(u_k); "
            "est.tau_dc = tau_dc + sigma_tau*N0, est.t_ro = t_ro + sigma_t_ro*N1, "
            "est.speed = speed*(1 + sigma_speed_rel*N2)"
        ),
        **body,
        "summary": {
            "n_cells": len(cells),
            "n_frames": {s: len(v) for s, v in frames.items()},
        },
        "content_sha256": sha256_json(body),
    }


def config_from_dict(d: Mapping[str, Any]) -> StressConfig:
    kw: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
    return StressConfig(**kw)


def validate_stress_lock(stress: Mapping[str, Any], eval_lock: Mapping[str, Any]) -> None:
    """Check the content hash, the eval-lock reference and the full re-derivation."""
    if stress.get("schema") != SCHEMA:
        raise StressLockError(f"unexpected schema {stress.get('schema')!r}")
    body = {k: stress[k] for k in ("eval_lock", "config", "cells", "frames")}
    if sha256_json(body) != stress["content_sha256"]:
        raise StressLockError("content_sha256 does not match the lockfile body")
    if stress["eval_lock"]["content_sha256"] != eval_lock["content_sha256"]:
        raise StressLockError("stress lockfile references a different eval lockfile")
    cfg = config_from_dict(stress["config"])
    rebuilt = build_stress_lock(eval_lock, cfg, eval_lock_file=stress["eval_lock"]["file"])
    if rebuilt["content_sha256"] != stress["content_sha256"]:
        raise StressLockError("stress lockfile does not re-derive from its seed rule")


def cell_map(stress: Mapping[str, Any]) -> dict[str, StressCell]:
    return {c["cell_id"]: StressCell(**c) for c in stress["cells"]}


def motion_params(
    stress: Mapping[str, Any], frame_entry: Mapping[str, Any], cell_id: str, *, estimated: bool
) -> MotionParams:
    """True (``estimated=False``) or compensator-side (``estimated=True``) motion parameters."""
    cfg = stress["config"]
    cell = cell_map(stress)[cell_id]
    belt = tuple(float(x) for x in frame_entry["belt_dir"])
    assert len(belt) == 3
    if not estimated:
        return MotionParams(
            speed_mm_s=cell.speed_mm_s,
            belt_dir=(belt[0], belt[1], belt[2]),
            tau_dc_s=cell.tau_dc_s,
            t_ro_s=float(cfg["t_ro_s"]),
            t_exp_s=float(cfg["t_exp_s"]),
        )
    est = next(c["est"] for c in frame_entry["cells"] if c["cell"] == cell_id)
    return MotionParams(
        speed_mm_s=float(est["speed_mm_s"]),
        belt_dir=(belt[0], belt[1], belt[2]),
        tau_dc_s=float(est["tau_dc_s"]),
        t_ro_s=float(est["t_ro_s"]),
        t_exp_s=float(cfg["t_exp_s"]),
    )


def main() -> None:
    """Write ``benchmarks/frozen/motion-stress-v1.lock.json`` and its ``.sha256`` file."""
    import json
    from pathlib import Path

    from rgbd_lab.data.bop import sha256_file

    frozen = Path(__file__).resolve().parents[3] / "benchmarks" / "frozen"
    eval_name = "rgbd-eval-v1.lock.json"
    eval_lock = json.loads((frozen / eval_name).read_text(encoding="utf-8"))
    stress = build_stress_lock(eval_lock, eval_lock_file=f"benchmarks/frozen/{eval_name}")
    validate_stress_lock(stress, eval_lock)
    out = frozen / "motion-stress-v1.lock.json"
    out.write_text(json.dumps(stress, indent=1) + "\n", encoding="utf-8")
    (frozen / (out.name + ".sha256")).write_text(f"{sha256_file(out)}  {out.name}\n")
    print(f"wrote {out} content_sha256={stress['content_sha256']} {stress['summary']}")


if __name__ == "__main__":
    main()
