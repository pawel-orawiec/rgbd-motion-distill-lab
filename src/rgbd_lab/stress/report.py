"""Build Gate R1 stress evidence from the per-frame sweep records (runs on CPU).

The GPU sweep appends one JSON line per ``test_eval`` frame::

    {"frame": "000004/000000", "scene": "000004",
     "evals": {method: {cell_id: {mode: FrameEval.to_dict()}}},
     "timing_ms": {segment: {cell_id: {mode: ms}}}}

The static cell ``v000`` has the single mode ``static``; moving cells have every fusion mode.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rgbd_lab.data.stress import STATIC_CELL
from rgbd_lab.eval.metrics import FrameEval, aggregate
from rgbd_lab.stress.metrics import h1_verdict, motion_centroid_summary, paired_mode_comparison

STATIC_MODE = "static"
COMPARISONS: tuple[tuple[str, str], ...] = (
    ("per_row", "none"),
    ("per_row", "frame"),
    ("frame", "none"),
    ("oracle_per_row", "per_row"),
)


def load_lines(path: str | Path) -> list[dict[str, Any]]:
    """Read sweep lines; a repeated frame (resumed run) keeps its last complete line."""
    by_frame: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if raw:
                line = json.loads(raw)
                by_frame[line["frame"]] = line
    return list(by_frame.values())


def _evals(
    lines: Sequence[Mapping[str, Any]], method: str, cell: str, mode: str
) -> list[FrameEval]:
    return [FrameEval.from_dict(ln["evals"][method][cell][mode]) for ln in lines]


def _cells_modes(lines: Sequence[Mapping[str, Any]], method: str) -> dict[str, list[str]]:
    first = lines[0]["evals"][method]
    return {cell: list(modes) for cell, modes in first.items()}


def method_report(
    lines: Sequence[Mapping[str, Any]], method: str, *, frame_order: Iterable[str] | None = None
) -> dict[str, Any]:
    """Static, per-cell × mode, motion-only, paired comparisons and H1 for one method."""
    if frame_order is not None:
        order = {k: i for i, k in enumerate(frame_order)}
        lines = sorted(lines, key=lambda ln: order[ln["frame"]])
    layout = _cells_modes(lines, method)
    static = _evals(lines, method, STATIC_CELL, STATIC_MODE)
    out: dict[str, Any] = {
        "method": method,
        "n_frames": len(lines),
        "static": aggregate(static),
        "cells": {},
        "comparisons": {},
    }
    h1_in: dict[str, dict[str, dict[str, dict[str, Any]]]] = {"gt": {}, "motion": {}}
    for cell, modes in layout.items():
        if cell == STATIC_CELL:
            continue
        evals = {m: _evals(lines, method, cell, m) for m in modes}
        block = {}
        for m, ev in evals.items():
            agg = aggregate(ev)
            mot = motion_centroid_summary(static, ev)
            block[m] = {"vs_gt": agg, "motion_only": mot}
            h1_in["gt"].setdefault(cell, {})[m] = agg["centroid_3d"]["overall"]  # type: ignore[index]
            h1_in["motion"].setdefault(cell, {})[m] = mot["overall"]
        out["cells"][cell] = block
        out["comparisons"][cell] = {
            f"{a}-{b}": {
                ref: paired_mode_comparison(evals[a], evals[b], ref=ref, static=static)
                for ref in ("gt", "motion")
            }
            for a, b in COMPARISONS
            if a in evals and b in evals
        }
    out["h1"] = {ref: h1_verdict(cells) for ref, cells in h1_in.items()}
    return out


def timing_samples(
    lines: Sequence[Mapping[str, Any]], segment: str, modes: Iterable[str]
) -> list[float]:
    """All timed samples of one segment over moving cells and the given modes."""
    wanted = set(modes)
    out: list[float] = []
    for ln in lines:
        for cell, per_mode in ln.get("timing_ms", {}).get(segment, {}).items():
            if cell == STATIC_CELL:
                continue
            out.extend(float(ms) for m, ms in per_mode.items() if m in wanted)
    return out
