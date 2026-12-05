"""Stress-run metrics: motion-induced centroid error, paired mode comparisons, H1 verdict.

Two references are reported for every 3D centroid (Gate R1 spec §4):

* **against GT** - the R0 evaluator (``FrameEval.centroid_err_mm``);
* **motion-only** - the shift of a method's centroid between the static cell and a moving cell,
  for the *same GT instance*, counted only where both predictions match that GT at IoU ≥ 0.5:
  ``|(c_moving - c_gt) - (c_static - c_gt)| = |c_moving - c_static|``. This removes the static
  segmentation error and the GT-centroid noise floor found in R0, leaving the motion effect.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from rgbd_lab.eval.bootstrap import paired_cluster_bootstrap, percentile_stat
from rgbd_lab.eval.metrics import (
    CENTROID_BUDGET_MM,
    REGIMES,
    FrameEval,
    centroid_stats,
    frame_counts,
)

Reference = Literal["gt", "motion"]


def motion_induced_errors(static: FrameEval, moving: FrameEval) -> list[float]:
    """Per GT instance: |c_moving - c_static| in mm (NaN unless both matched with a centroid)."""
    if static.frame != moving.frame or static.n_gt != moving.n_gt:
        raise ValueError("static and moving evaluations must be the same frame")
    out = []
    for g in range(moving.n_gt):
        vs = np.asarray(static.centroid_err_vec_mm[g], dtype=np.float64)
        vm = np.asarray(moving.centroid_err_vec_mm[g], dtype=np.float64)
        ok = np.isfinite(vs).all() and np.isfinite(vm).all()
        out.append(float(np.linalg.norm(vm - vs)) if ok else float("nan"))
    return out


def instance_errors(
    evals: Sequence[FrameEval], static: Sequence[FrameEval] | None, ref: Reference
) -> tuple[NDArray[np.float64], list[str], list[str], list[str]]:
    """Flat per-GT errors (NaN where undefined) with scene, regime and instance keys."""
    errs: list[float] = []
    scenes: list[str] = []
    regimes: list[str] = []
    keys: list[str] = []
    for i, fe in enumerate(evals):
        if ref == "gt":
            e = list(fe.centroid_err_mm)
        else:
            if static is None:
                raise ValueError("motion-only errors need the static evaluations")
            e = motion_induced_errors(static[i], fe)
        errs.extend(e)
        scenes.extend([fe.scene] * fe.n_gt)
        regimes.extend(fe.gt_regimes)
        keys.extend(f"{fe.frame}#{g}" for g in range(fe.n_gt))
    return np.asarray(errs, dtype=np.float64), scenes, regimes, keys


def motion_centroid_summary(
    static: Sequence[FrameEval], moving: Sequence[FrameEval], *, seed: int = 0
) -> dict[str, Any]:
    """Motion-only centroid statistics, overall and per regime (same format as R0)."""
    errs, scenes, regimes, _ = instance_errors(moving, static, "motion")
    ok = np.isfinite(errs)
    out: dict[str, Any] = {}
    for group in ("overall", *REGIMES):
        sel = ok if group == "overall" else ok & (np.asarray(regimes) == group)
        out[group] = centroid_stats(
            errs[sel], [s for s, k in zip(scenes, sel, strict=True) if k], seed
        )
    out["n_pairs_undefined"] = int((~ok).sum())
    return out


def paired_mode_comparison(
    a: Sequence[FrameEval],
    b: Sequence[FrameEval],
    *,
    ref: Reference,
    static: Sequence[FrameEval] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Difference ``a - b`` in centroid p95 and mean, paired on GT instances defined in both.

    Negative values mean mode ``a`` has the smaller error.
    """
    ea, sc, _, ka = instance_errors(a, static, ref)
    eb, _, _, kb = instance_errors(b, static, ref)
    if ka != kb:
        raise ValueError("modes must cover the same frames in the same order")
    both = np.isfinite(ea) & np.isfinite(eb)
    clusters = [s for s, k in zip(sc, both, strict=True) if k]
    xa, xb = ea[both], eb[both]
    return {
        "reference": ref,
        "n_paired": int(both.sum()),
        "n_defined_only_in_a": int((np.isfinite(ea) & ~np.isfinite(eb)).sum()),
        "n_defined_only_in_b": int((~np.isfinite(ea) & np.isfinite(eb)).sum()),
        "p95_diff_mm": paired_cluster_bootstrap(xa, xb, clusters, percentile_stat(95), seed=seed),
        "mean_diff_mm": paired_cluster_bootstrap(
            xa, xb, clusters, lambda x: float(x.mean()) if x.size else float("nan"), seed=seed
        ),
    }


def h1_verdict(
    cells: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    budget_mm: float = CENTROID_BUDGET_MM,
) -> dict[str, Any]:
    """Pre-registered H1 rule, applied per reference.

    ``cells[cell_id][mode]`` is a centroid block with ``p95_mm`` and ``p95_bootstrap.ucb95``
    (overall group) for every *moving* cell. H1 is **supported** when, in every moving cell,
    the uncompensated p95 exceeds the budget *and* the per-row compensated p95 upper bound
    (UCB95) is below it. It is **falsified** otherwise, with the failing cells listed:

    * ``no_inflation`` - uncompensated p95 already within the budget;
    * ``not_restored`` - per-row compensated UCB95 at or above the budget.
    """
    failing: dict[str, list[str]] = {"no_inflation": [], "not_restored": []}
    rows = {}
    for cell_id, modes in sorted(cells.items()):
        none_p95 = float(modes["none"]["p95_mm"])
        pr_ucb = float(modes["per_row"]["p95_bootstrap"]["ucb95"])
        rows[cell_id] = {"none_p95_mm": none_p95, "per_row_p95_ucb95_mm": pr_ucb}
        if not none_p95 > budget_mm:
            failing["no_inflation"].append(cell_id)
        if not pr_ucb < budget_mm:
            failing["not_restored"].append(cell_id)
    supported = bool(cells) and not failing["no_inflation"] and not failing["not_restored"]
    return {
        "budget_mm": budget_mm,
        "rule": "every moving cell: none p95 > budget AND per_row p95 UCB95 < budget",
        "verdict": "supported" if supported else "falsified",
        "failing_cells": failing,
        "cells": rows,
    }


def _f1_of(counts: NDArray[np.int64]) -> float:
    tp, fp, fn = (int(x) for x in counts.sum(axis=0))
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else float("nan")


def paired_f1_comparison(
    a: Sequence[FrameEval],
    b: Sequence[FrameEval],
    *,
    thr: float = 0.5,
    group: str = "overall",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Difference ``F1(a) - F1(b)`` at IoU ``thr``, with a paired scene-cluster bootstrap.

    ``a`` and ``b`` are two methods (or conditions) on the same frames in the same order. Each
    replicate resamples whole scenes and recomputes both pooled F1 values on the same draw.
    Positive values mean ``a`` is better.
    """
    if [f.frame for f in a] != [f.frame for f in b]:
        raise ValueError("a and b must cover the same frames in the same order")
    ca = np.array([[c.tp, c.fp, c.fn] for c in (frame_counts(f, thr)[group] for f in a)])
    cb = np.array([[c.tp, c.fp, c.fn] for c in (frame_counts(f, thr)[group] for f in b)])
    ca, cb = ca.reshape(-1, 3), cb.reshape(-1, 3)
    labels = np.asarray([str(f.scene) for f in a])
    uniq = np.unique(labels)
    idx_by = [np.flatnonzero(labels == c) for c in uniq]
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for r in range(n_boot):
        pick = np.concatenate([idx_by[i] for i in rng.integers(0, len(idx_by), size=len(idx_by))])
        reps[r] = _f1_of(ca[pick]) - _f1_of(cb[pick])
    fa, fb = _f1_of(ca), _f1_of(cb)
    return {
        "group": group,
        "iou": thr,
        "f1_a": fa,
        "f1_b": fb,
        "diff": {
            "point": fa - fb,
            "ci95_low": float(np.nanpercentile(reps, 2.5)),
            "ci95_high": float(np.nanpercentile(reps, 97.5)),
            "n_frames": len(a),
            "n_clusters": int(len(uniq)),
            "n_boot": int(n_boot),
            "seed": int(seed),
        },
    }
