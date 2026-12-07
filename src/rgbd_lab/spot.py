"""Gate R4 L4 spot reproducibility check against R3 ``val_tune`` run 4 (spec R4 §4).

Two steps, both on the CPU:

1. ``reference``: before any GPU session, read run 4's merged per-frame file (kept outside git,
   pinned by SHA-256 in ``artifacts/r3/README.md``) and write the values the spot run must
   reproduce on all ``val_tune`` frames to ``artifacts/r4/spot_reference.json``.
2. ``compare``: after the session, score the spot workers' per-frame files against that
   reference with the tolerances fixed here, and run the paired Triton-vs-PyTorch prep check.

Run: ``uv run python -m rgbd_lab.spot reference --run4 PATH`` and
``uv run python -m rgbd_lab.spot compare --spot-dir DIR``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rgbd_lab.data.bop import sha256_file
from rgbd_lab.edge.selection import _f1, accuracy_check
from rgbd_lab.eval.metrics import FrameEval
from rgbd_lab.eval.timing import MIN_TIMED
from rgbd_lab.stress.metrics import paired_f1_comparison

N_FRAMES = 0  # 0 = every val_tune frame (the first frames are easy isolated scenes, F1 = 1)
CONDITIONS = ("v000/static", "v200_t33.3/per_row", "v250_t33.3/per_row")
VARIANTS = ("fp32_vendor", "bf16_compile")
REFERENCE = "fp32_vendor"
SELECTED = "bf16_compile"
KERNEL_VARIANT = "fp32_vendor"  # run 4 already times both prep paths for this variant
RUN4_SHA256 = "d69f0b4ec0c069a7e6165f294e5e4b05de827046bd68b0667e03e322126c3568"

# Tolerances, fixed before the session (spec R4 §4).
F1_ABS_TOL = 0.005  # each variant's F1 per condition against run 4, absolute
DRIFT_LIMIT_MM = 0.3  # selected-variant drift p95 against the reference, each condition
P99_REL_TOL = 0.10  # end-to-end p99 per variant against run 4 on the same frames
KERNEL_F1_TOL = 0.005  # paired |dF1| CI must include 0 or lie within this band
KERNEL_DRIFT_MM = 0.1  # Triton vs PyTorch prep centroid drift p95, each condition


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def _evals(lines: Sequence[Mapping[str, Any]], var: str, cond: str) -> list[FrameEval]:
    return [FrameEval.from_dict(ln["evals"][var][cond]) for ln in lines]


def _e2e(lines: Sequence[Mapping[str, Any]], var: str) -> list[float]:
    return [float(ln["ms"][c][var]["e2e"]) for ln in lines for c in CONDITIONS]


def _p99(times: Sequence[float]) -> float:
    return float(np.percentile(np.asarray(times, dtype=np.float64), 99))


def measure(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """F1 per variant and condition, selected-vs-reference drift, and e2e p99 per variant."""
    f1 = {v: {c: _f1(_evals(lines, v, c)) for c in CONDITIONS} for v in VARIANTS}
    drift = {
        c: accuracy_check(_evals(lines, SELECTED, c), _evals(lines, REFERENCE, c))[
            "centroid_drift_p95_mm"
        ]
        for c in CONDITIONS
    }
    p99 = {v: _p99(_e2e(lines, v)) for v in VARIANTS}
    n_timed = len(lines) * len(CONDITIONS)
    return {"f1": f1, "drift_p95_mm": drift, "e2e_p99_ms": p99, "n_timed": n_timed}


def build_reference(run4: Path, n_frames: int = N_FRAMES) -> dict[str, Any]:
    sha = sha256_file(run4)
    lines = _lines(run4)
    if n_frames:
        if len(lines) < n_frames:
            raise ValueError(f"run 4 has only {len(lines)} frames")
        lines = lines[:n_frames]
    return {
        "schema": "rgbd-r4-spot-reference/v1",
        "split": "val_tune",
        "source": "R3 val_tune run 4 merged per-frame file (kept outside git)",
        "source_sha256": sha,
        "source_sha256_matches_r3_readme": sha == RUN4_SHA256,
        "frames": [ln["frame"] for ln in lines],
        "conditions": list(CONDITIONS),
        "tolerances": {
            "f1_abs": F1_ABS_TOL,
            "drift_p95_mm_lt": DRIFT_LIMIT_MM,
            "e2e_p99_rel": P99_REL_TOL,
            "kernel_f1_abs": KERNEL_F1_TOL,
            "kernel_drift_p95_mm_lt": KERNEL_DRIFT_MM,
        },
        "run4": measure(lines),
    }


def kernel_check(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Paired Triton vs PyTorch prep on the same network, frames and conditions."""
    torch_name = f"{KERNEL_VARIANT}+torch_prep"
    cells: dict[str, Any] = {}
    for c in CONDITIONS:
        tri, tor = _evals(lines, KERNEL_VARIANT, c), _evals(lines, torch_name, c)
        d = paired_f1_comparison(tri, tor)["diff"]
        drift = accuracy_check(tri, tor)["centroid_drift_p95_mm"]
        f1_ok = (d["ci95_low"] <= 0.0 <= d["ci95_high"]) or (
            -KERNEL_F1_TOL <= d["ci95_low"] and d["ci95_high"] <= KERNEL_F1_TOL
        )
        cells[c] = {
            "f1_triton_minus_torch": d,
            "drift_p95_mm": drift,
            "passes": bool(f1_ok and drift < KERNEL_DRIFT_MM),
        }
    return {
        "variant": KERNEL_VARIANT,
        "cells": cells,
        "passes": all(x["passes"] for x in cells.values()),
    }


STAGES = ("prep", "plane", "predict", "centroids", "e2e")


def latency_by_stage(lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """p50/p95/p99 ms per variant and pipeline stage over every timed frame (diagnostic only)."""
    out: dict[str, Any] = {}
    for v in VARIANTS:
        out[v] = {}
        for st in STAGES:
            t = [
                float(ln["ms"][c][v][st])
                for ln in lines
                for c in CONDITIONS
                if isinstance(ln["ms"][c][v].get(st), (int, float))
            ]
            if t:
                a = np.asarray(t, dtype=np.float64)
                out[v][st] = {f"p{q}": float(np.percentile(a, q)) for q in (50, 95, 99)}
        e2e = np.asarray(_e2e(lines, v), dtype=np.float64)
        out[v]["e2e_over_10ms_fraction"] = float(np.mean(e2e > 10.0))
    return out


def compare(
    reference: Mapping[str, Any],
    lines: Sequence[Mapping[str, Any]],
    run4_lines: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    frames = [ln["frame"] for ln in lines]
    if frames != reference["frames"]:
        raise ValueError("the spot run must cover exactly the reference frames, in order")
    ref, now = reference["run4"], measure(lines)
    f1 = {
        v: {
            c: {
                "run4": ref["f1"][v][c],
                "spot": now["f1"][v][c],
                "passes": abs(now["f1"][v][c] - ref["f1"][v][c]) <= F1_ABS_TOL,
            }
            for c in CONDITIONS
        }
        for v in VARIANTS
    }
    drift = {
        c: {"spot": now["drift_p95_mm"][c], "passes": now["drift_p95_mm"][c] < DRIFT_LIMIT_MM}
        for c in CONDITIONS
    }
    p99 = {
        v: {
            "run4": ref["e2e_p99_ms"][v],
            "spot": now["e2e_p99_ms"][v],
            "rel_change": now["e2e_p99_ms"][v] / ref["e2e_p99_ms"][v] - 1.0,
            "passes": abs(now["e2e_p99_ms"][v] / ref["e2e_p99_ms"][v] - 1.0) <= P99_REL_TOL,
        }
        for v in VARIANTS
    }
    parts = {
        "f1": all(x["passes"] for v in f1.values() for x in v.values()),
        "drift": all(x["passes"] for x in drift.values()),
        "e2e_p99": all(x["passes"] for x in p99.values()),
        "rule1_timed_frames": now["n_timed"] >= MIN_TIMED,
    }
    kern = kernel_check(lines)
    return {
        "schema": "rgbd-r4-spot/v1",
        "reference_sha256": reference.get("source_sha256"),
        "n_frames": len(lines),
        "f1": f1,
        "drift": drift,
        "e2e_p99": p99,
        "parts": parts,
        "reproduced": all(parts.values()),
        "kernel_check": kern,
        "latency_by_stage": {
            "note": "diagnostic, not part of the pass rule",
            "spot": latency_by_stage(lines),
            "run4": None if run4_lines is None else latency_by_stage(run4_lines),
        },
    }


def merge_workers(spot_dir: Path) -> list[dict[str, Any]]:
    """Merge the per-variant worker files (``val_tune_<variant>.jsonl``) frame by frame."""
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for v in VARIANTS:
        for ln in _lines(spot_dir / f"val_tune_{v}.jsonl"):
            key = ln["frame"]
            if key not in merged:
                merged[key] = {"frame": key, "scene": ln["scene"], "evals": {}, "ms": {}}
                order.append(key)
            merged[key]["evals"].update(ln["evals"])
            for c, ms in ln["ms"].items():
                merged[key]["ms"].setdefault(c, {}).update(ms)
    return [merged[k] for k in order]


def _nan_free(obj: Any) -> Any:
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _nan_free(x) for k, x in obj.items()}
    if isinstance(obj, list):
        return [_nan_free(x) for x in obj]
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--run4", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--spot-dir", type=Path, required=True)
    c.add_argument("--run4", type=Path, default=None, help="run-4 file, SHA-checked")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    out = repo / "artifacts" / "r4"
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "reference":
        rec = build_reference(args.run4)
        path = out / "spot_reference.json"
    else:
        ref = json.loads((out / "spot_reference.json").read_text())
        run4 = None
        if args.run4 is not None:
            if sha256_file(args.run4) != ref["source_sha256"]:
                raise ValueError("run-4 file does not match the reference SHA-256")
            run4 = _lines(args.run4)
        rec = compare(ref, merge_workers(args.spot_dir), run4)
        path = out / "spot_check.json"
    path.write_text(json.dumps(_nan_free(rec), indent=2, sort_keys=True) + "\n")
    print(f"wrote {path.relative_to(repo)}")


if __name__ == "__main__":
    main()
