"""Pre-registered R3 accuracy limits, deployment-variant selection and H4 verdict (spec R3 §4).

Written before any R3 GPU run. ``val_tune`` evidence drives :func:`select_variant`; the
``test_eval`` record only feeds :func:`h4_verdict`, after the selection is frozen.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from rgbd_lab.eval.metrics import FrameEval, frame_counts
from rgbd_lab.stress.metrics import motion_centroid_summary, paired_mode_comparison

F1_LOSS_LIMIT = 0.015  # relative mask F1@0.5 loss, strictly below
DRIFT_LIMIT_MM = 0.3  # p95 centroid drift against the reference run, strictly below
P99_BUDGET_MS = 10.0  # end-to-end batch-1 p99 on L4, strictly below
SPEEDUP_ALT = 2.5  # plan's alternative: p99 speed-up over bf16_eager + PyTorch prep
TIE_MS = 0.1  # p99 ties go to variants that run without native FP8
FP8_VARIANTS = frozenset({"fp8_l4", "fp8_l4_mixed"})
REFERENCES = ("fp32_vendor", "bf16_eager")  # limits must hold against both (spec R3 §4)


def _f1(evals: Sequence[FrameEval]) -> float:
    tp = fp = fn = 0
    for fe in evals:
        c = frame_counts(fe, 0.5)["overall"]
        tp, fp, fn = tp + c.tp, fp + c.fp, fn + c.fn
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else math.nan


def accuracy_check(
    variant: Sequence[FrameEval], reference: Sequence[FrameEval], *, seed: int = 0
) -> dict[str, Any]:
    """Relative F1 loss and centroid drift of ``variant`` against ``reference`` (same frames)."""
    if [f.frame for f in variant] != [f.frame for f in reference]:
        raise ValueError("variant and reference must cover the same frames in the same order")
    f_var, f_ref = _f1(variant), _f1(reference)
    loss = (f_ref - f_var) / f_ref if f_ref else math.nan
    drift = motion_centroid_summary(reference, variant, seed=seed)["overall"]
    p95 = float(drift.get("p95_mm", math.nan))
    return {
        "f1_variant": f_var,
        "f1_reference": f_ref,
        "rel_f1_loss": loss,
        "centroid_drift": drift,
        "centroid_drift_p95_mm": p95,
        "centroid_vs_gt_diff": paired_mode_comparison(variant, reference, ref="gt", seed=seed),
        "passes": bool(loss < F1_LOSS_LIMIT and p95 < DRIFT_LIMIT_MM),
    }


def passes_all(checks: Mapping[str, Mapping[str, Any]]) -> bool:
    """A variant passes only if it meets the limits against every reference in ``REFERENCES``."""
    missing = [r for r in REFERENCES if r not in checks]
    if missing:
        raise ValueError(f"accuracy checks missing for references {missing}")
    return all(bool(checks[r]["passes"]) for r in REFERENCES)


def select_variant(candidates: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Fastest passing variant by end-to-end p99 (``val_tune``); ties favour non-FP8.

    ``candidates[name]`` holds ``p99_ms`` and ``passes`` (from :func:`passes_all`).
    """
    ok = {n: float(c["p99_ms"]) for n, c in candidates.items() if c["passes"]}
    if not ok:
        return {"selected": None, "reason": "no variant meets the accuracy limits", "passing": []}
    best = min(ok.values())
    near = sorted(
        (n for n, p in ok.items() if p <= best + TIE_MS),
        key=lambda n: (n in FP8_VARIANTS, ok[n], n),
    )
    return {
        "selected": near[0],
        "reason": "lowest end-to-end p99 among passing variants; ties within "
        f"{TIE_MS} ms go to variants without native FP8",
        "passing": sorted(ok, key=lambda n: ok[n]),
        "tied": near,
    }


def h4_verdict(
    selected_p99_ms: float,
    baseline_bf16_eager_p99_ms: float,
    test_checks: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """H4 on ``test_eval``: latency (budget or speed-up) and accuracy in every recorded cell.

    ``test_checks[cell]`` is :func:`accuracy_check` against ``fp32_vendor`` for that cell.
    """
    speedup = baseline_bf16_eager_p99_ms / selected_p99_ms if selected_p99_ms > 0 else math.nan
    budget_ok = selected_p99_ms < P99_BUDGET_MS
    speedup_ok = speedup >= SPEEDUP_ALT
    acc = {c: bool(chk["passes"]) for c, chk in test_checks.items()}
    latency_ok = budget_ok or speedup_ok
    holds = latency_ok and bool(acc) and all(acc.values())
    return {
        "verdict": "met" if holds else "missed",
        "p99_ms": selected_p99_ms,
        "p99_budget_met": budget_ok,
        "speedup_vs_bf16_eager": speedup,
        "speedup_alt_met": speedup_ok,
        "latency_met_by": "budget" if budget_ok else ("speedup" if speedup_ok else None),
        "accuracy_by_cell": acc,
        "limits": {
            "rel_f1_loss_lt": F1_LOSS_LIMIT,
            "centroid_drift_p95_mm_lt": DRIFT_LIMIT_MM,
            "p99_ms_lt": P99_BUDGET_MS,
            "speedup_ge": SPEEDUP_ALT,
        },
    }
