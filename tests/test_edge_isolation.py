"""Merging per-variant R3 sweeps and raw-output parity (CPU only)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from rgbd_lab.edge.isolation import merge_lines, parity_stats, top_scores


def _line(frame: str, var: str, cond: str = "v000/static") -> dict[str, Any]:
    return {
        "frame": frame,
        "scene": frame[:2],
        "evals": {var: {cond: {"n": 1}}},
        "ms": {cond: {var: {"e2e": 1.0}}},
    }


def test_merge_keeps_base_order_and_fields() -> None:
    base: list[dict[str, Any]] = [
        {"frame": "s1/2", "scene": "s1", "kernel": {"c": 1}, "ms": {"c": {"prep_triton": 0.7}}},
        {"frame": "s1/1", "scene": "s1", "kernel": {"c": 2}, "ms": {"c": {"prep_triton": 0.8}}},
    ]
    a: list[dict[str, Any]] = [
        {"frame": f, "scene": "s1", "evals": {"a": {"c": f}}, "ms": {"c": {"a": {"e2e": 1}}}}
        for f in ("s1/1", "s1/2")
    ]
    b: list[dict[str, Any]] = [
        {"frame": f, "scene": "s1", "evals": {"b": {"c": f}}, "ms": {"c": {"b": {"e2e": 2}}}}
        for f in ("s1/2", "s1/1")
    ]
    out = merge_lines(base, {"a": a, "b": b})
    assert [ln["frame"] for ln in out] == ["s1/2", "s1/1"]
    assert out[0]["kernel"] == {"c": 1}
    assert set(out[0]["evals"]) == {"a", "b"} and out[1]["evals"]["b"] == {"c": "s1/1"}
    assert set(out[0]["ms"]["c"]) == {"prep_triton", "a", "b"}
    assert base[0]["ms"]["c"] == {"prep_triton": 0.7}  # inputs not mutated


def test_merge_without_base_and_clashes() -> None:
    out = merge_lines(
        [], {"a": [_line("s1/1", "a")], "b": [_line("s1/1", "b"), _line("s2/1", "b")]}
    )
    assert [ln["frame"] for ln in out] == ["s1/1", "s2/1"]
    assert set(out[0]["evals"]) == {"a", "b"} and set(out[1]["evals"]) == {"b"}
    with pytest.raises(ValueError, match="written twice"):
        merge_lines([], {"a": [_line("s1/1", "a")], "a2": [_line("s1/1", "a")]})
    bad = _line("s1/1", "b")
    bad["scene"] = "zz"
    with pytest.raises(ValueError, match="scene differs"):
        merge_lines([], {"a": [_line("s1/1", "a")], "b": [bad]})


def test_top_scores_order_free() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(1, 50, 2))
    perm = logits[:, rng.permutation(50)]
    assert np.array_equal(top_scores(logits, 5), top_scores(perm, 5))
    assert np.all(np.diff(top_scores(logits, 5)) <= 0)


def test_parity_stats() -> None:
    rng = np.random.default_rng(1)
    ref = [
        [rng.normal(size=(1, 10, 4)), rng.normal(size=(1, 10, 1)), rng.normal(size=(1, 10, 3, 3))]
        for _ in range(3)
    ]
    same = parity_stats(ref, [list(r) for r in ref])
    assert same["n_frames"] == 3 and same["boxes_max"] == 0 and same["top_scores_max"] == 0
    shifted = [[r[0] + 0.5, r[1], r[2]] for r in ref]
    reordered = [[s[2], s[0], s[1]] for s in shifted]  # matched by shape, not position
    st = parity_stats(ref, reordered)
    assert st["boxes_max"] == pytest.approx(0.5) and st["logits_max"] == 0
    with pytest.raises(ValueError):
        parity_stats(ref, ref[:2])
