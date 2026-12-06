"""Helpers for running each R3 variant in its own process and merging the results.

Several RF-DETR predictors built in one CUDA process changed each other's outputs on the L4
(spec R3 decision log), so the R3 stages run every variant alone (``--stage worker`` in
``benchmarks/colab/r3_edge.py``) and merge the per-variant sweeps here. Pure functions, CPU
tested.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

TOP_K = 20


def top_scores(logits: np.ndarray, k: int = TOP_K) -> np.ndarray:
    """The ``k`` highest per-query scores, ``sigmoid(max over classes)``, in descending order.

    Order-free: two-stage query selection may reorder queries at low precision.
    """
    s = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64).max(-1).ravel()))
    return np.sort(s)[::-1][:k]


def parity_stats(
    ref: Sequence[Sequence[np.ndarray]], var: Sequence[Sequence[np.ndarray]], k: int = TOP_K
) -> dict[str, Any]:
    """Raw-output parity of one variant against a reference on the same frames, same order.

    Each frame holds ``(boxes, logits, mask_logits)`` for the reference; the variant's arrays
    are matched by shape (exporters may reorder outputs). ``*_max`` is the worst frame,
    ``*_mean`` the mean over frames of the per-frame mean absolute error.
    """
    if len(ref) != len(var):
        raise ValueError("reference and variant must cover the same frames")
    acc: dict[str, list[float]] = {}
    for r, o in zip(ref, var, strict=True):
        by_shape = {tuple(a.shape): np.asarray(a) for a in o}
        logits = by_shape.get(tuple(r[1].shape))
        if logits is not None:
            d_top = np.abs(top_scores(r[1], k) - top_scores(logits, k)).max()
            acc.setdefault("top_scores_max", []).append(float(d_top))
        for name, a in zip(("boxes", "logits", "mask_logits"), r, strict=True):
            b = by_shape.get(tuple(a.shape))
            if b is None:
                continue
            d = np.abs(np.asarray(a, dtype=np.float64) - b)
            acc.setdefault(f"{name}_max", []).append(float(d.max()))
            acc.setdefault(f"{name}_mean", []).append(float(d.mean()))
    out: dict[str, Any] = {
        key: (max(vals) if key.endswith("_max") else float(np.mean(vals)))
        for key, vals in acc.items()
    }
    out["n_frames"] = len(ref)
    return out


def merge_lines(
    base: Sequence[Mapping[str, Any]], per_variant: Mapping[str, Sequence[Mapping[str, Any]]]
) -> list[dict[str, Any]]:
    """One line per frame with every variant's ``evals`` and per-condition ``ms`` timings.

    ``base`` (for example the model-free kernel sweep) fixes the frame order; frames only
    the variants cover are appended in the order first seen. A variant writing the same key
    as another raises, so one variant can never overwrite another's record.
    """
    merged: dict[str, dict[str, Any]] = {}

    def slot(ln: Mapping[str, Any]) -> dict[str, Any]:
        if ln["frame"] not in merged:
            merged[ln["frame"]] = {
                "frame": ln["frame"],
                "scene": ln["scene"],
                "evals": {},
                "ms": {},
            }
        m = merged[ln["frame"]]
        if m["scene"] != ln["scene"]:
            raise ValueError(f"frame {ln['frame']}: scene differs between sweeps")
        return m

    for ln in base:
        m = slot(ln)
        for key, val in ln.items():
            if key not in ("frame", "scene", "evals", "ms"):
                m[key] = val
        for c, ms in ln.get("ms", {}).items():
            m["ms"][c] = dict(ms)
        m["evals"].update(ln.get("evals", {}))
    for name, lines in per_variant.items():
        for ln in lines:
            m = slot(ln)
            for var, ev in ln["evals"].items():
                if var in m["evals"]:
                    raise ValueError(f"frame {ln['frame']}: evals of {var} written twice ({name})")
                m["evals"][var] = ev
            for c, ms in ln["ms"].items():
                dst = m["ms"].setdefault(c, {})
                clash = set(dst) & set(ms)
                if clash:
                    raise ValueError(f"frame {ln['frame']}: timings {sorted(clash)} written twice")
                dst.update(ms)
    return list(merged.values())
