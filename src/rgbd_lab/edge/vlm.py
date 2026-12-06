"""System 2 VLM crop stress (spec R3 §7): instance sampling, crops, questions and scoring.

Everything here is fixed before the first VLM run. The model only answers; this module picks
the instances, builds the crop boxes, parses the answers and scores agreement with the
model's own static answers, with scene-cluster paired bootstrap intervals.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rgbd_lab.eval.bootstrap import cluster_bootstrap, paired_cluster_bootstrap

SAMPLE_TAG = "r3-vlm-v1"
N_INSTANCES = 600
MIN_AREA_PX = 900  # visible GT mask area; smaller parts give crops with nothing to describe
PAD_FRAC = 0.15
CROP_LONG_SIDE = 224
COUNT_MIN_FRAC = 0.2  # a GT instance counts as visible if >= 20 % of its mask is in the crop
CONDITIONS = ("static", "uncorrected", "corrected")
CELL = "v200_t33.3"
QUESTIONS: dict[str, str] = {
    "count": "How many separate objects are fully or partly visible in this image? "
    "Answer with a number.",
    "blur": "Is the main object in this image blurred? Answer yes or no.",
    "shape": "Describe the shape of the main object in at most five words.",
}
MAX_NEW_TOKENS = 16
_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}


def _key(frame: str, gt_index: int) -> str:
    return hashlib.sha256(f"{SAMPLE_TAG}|{frame}|{gt_index}".encode()).hexdigest()


def select_instances(
    candidates: Sequence[Mapping[str, Any]], n: int = N_INSTANCES
) -> list[dict[str, Any]]:
    """Hash-ordered, regime x scene stratified draw of up to ``n`` instances.

    ``candidates`` carry ``scene``, ``frame``, ``gt_index``, ``regime`` and ``area_px``. Strata
    are visited round-robin in sorted order; inside a stratum the order is the SHA-256 key.
    """
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        if int(c["area_px"]) >= MIN_AREA_PX:
            strata[(str(c["regime"]), str(c["scene"]))].append(dict(c))
    for v in strata.values():
        v.sort(key=lambda c: _key(str(c["frame"]), int(c["gt_index"])))
    order = sorted(strata)
    out: list[dict[str, Any]] = []
    depth = 0
    while len(out) < n and any(len(strata[k]) > depth for k in order):
        for k in order:
            if depth < len(strata[k]) and len(out) < n:
                out.append(strata[k][depth])
        depth += 1
    return out


def crop_box(mask: NDArray[np.bool_], pad: float = PAD_FRAC) -> tuple[int, int, int, int]:
    """Padded bounding box ``(x0, y0, x1, y1)`` (exclusive end) of a mask, clipped to the image."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("empty mask")
    h, w = mask.shape
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    px, py = round(pad * (x1 - x0)), round(pad * (y1 - y0))
    return max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)


def count_in_box(masks: Sequence[NDArray[np.bool_]], box: tuple[int, int, int, int]) -> int:
    """GT instances with at least ``COUNT_MIN_FRAC`` of their visible mask inside ``box``."""
    x0, y0, x1, y1 = box
    n = 0
    for m in masks:
        area = int(m.sum())
        if area and int(m[y0:y1, x0:x1].sum()) >= COUNT_MIN_FRAC * area:
            n += 1
    return n


def parse_count(text: str) -> int | None:
    t = text.lower()
    m = re.search(r"\d+", t)
    if m:
        return int(m.group())
    for tok in re.findall(r"[a-z]+", t):
        if tok in _WORDS:
            return _WORDS[tok]
    return None


def parse_yes_no(text: str) -> bool | None:
    toks: list[str] = re.findall(r"[a-z]+", text.lower())
    if not toks:
        return None
    if toks[0] in ("yes", "no"):
        return toks[0] == "yes"
    has_y, has_n = "yes" in toks, "no" in toks
    return has_y if has_y != has_n else None


def normalise_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def token_f1(a: str, b: str) -> float:
    ta, tb = normalise_text(a).split(), normalise_text(b).split()
    if not ta and not tb:
        return 1.0
    common = sum(min(ta.count(t), tb.count(t)) for t in set(ta))
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def _agree(q: str, a: str, b: str) -> float:
    if q == "count":
        ca, cb = parse_count(a), parse_count(b)
        return float(ca is not None and ca == cb)
    if q == "blur":
        ya, yb = parse_yes_no(a), parse_yes_no(b)
        return float(ya is not None and ya == yb)
    return float(normalise_text(a) == normalise_text(b))


def score(records: Sequence[Mapping[str, Any]], *, seed: int = 0) -> dict[str, Any]:
    """Agreement with static answers per condition, count accuracy, corrected-vs-uncorrected.

    Each record: ``scene``, ``gt_count`` and ``answers[condition][question] -> text``.
    """
    scenes = [str(r["scene"]) for r in records]
    mean = _mean
    out: dict[str, Any] = {"n_instances": len(records), "questions": dict(QUESTIONS)}
    per: dict[str, dict[str, NDArray[np.float64]]] = {}
    for cond in ("uncorrected", "corrected"):
        per[cond] = {}
        for q in QUESTIONS:
            per[cond][q] = np.array(
                [_agree(q, r["answers"][cond][q], r["answers"]["static"][q]) for r in records]
            )
        per[cond]["shape_token_f1"] = np.array(
            [
                token_f1(r["answers"][cond]["shape"], r["answers"]["static"]["shape"])
                for r in records
            ]
        )
    out["agreement_with_static"] = {
        cond: {k: cluster_bootstrap(v, scenes, mean, seed=seed) for k, v in per[cond].items()}
        for cond in per
    }
    out["corrected_minus_uncorrected"] = {
        k: paired_cluster_bootstrap(
            per["corrected"][k], per["uncorrected"][k], scenes, mean, seed=seed
        )
        for k in per["corrected"]
    }
    acc: dict[str, Any] = {}
    for cond in CONDITIONS:
        hits = np.array(
            [float(parse_count(r["answers"][cond]["count"]) == int(r["gt_count"])) for r in records]
        )
        acc[cond] = cluster_bootstrap(hits, scenes, mean, seed=seed)
    out["count_accuracy_vs_gt"] = acc
    out["unparsed"] = {
        cond: {
            "count": sum(parse_count(r["answers"][cond]["count"]) is None for r in records),
            "blur": sum(parse_yes_no(r["answers"][cond]["blur"]) is None for r in records),
        }
        for cond in CONDITIONS
    }
    return out


def _mean(x: NDArray[np.float64]) -> float:
    return float(x.mean()) if x.size else float("nan")
