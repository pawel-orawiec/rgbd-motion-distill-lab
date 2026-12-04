"""Class-agnostic instance-mask and metric 3D centroid evaluation.

Conventions (fixed before any baseline was run):

* **Valid GT**: objects with visible fraction >= 0.1 (BOP convention). Less visible objects are
  *ignore regions*: an unmatched prediction whose area lies >= 50% inside the union of ignore
  masks is dropped (neither TP nor FP).
* **F1@t / centroid errors**: one-to-one Hungarian matching maximizing IoU among pairs with
  IoU >= t. 3D centroid errors (mm) are reported for TP pairs at t = 0.5; misses and false
  positives are counted separately.
* **mAP@[0.5:0.95]**: COCO-style greedy matching by descending score, 101-point interpolated
  precision, averaged over IoU thresholds 0.50:0.05:0.95, pooled over all frames.
* **Per-regime F1**: TP/FN by the GT object's regime; an unmatched prediction is attributed as
  FP to the regime of the valid GT it overlaps most (IoU > 0), or to ``background`` (overall
  only) when it overlaps none.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from rgbd_lab.eval.bootstrap import cluster_bootstrap, percentile_stat
from rgbd_lab.eval.centroid import DEFAULT_CENTROID, CentroidConfig, robust_centroid_mm

REGIMES = ("isolated", "cluttered_touching", "thin_or_low_height")
AP_THRESHOLDS = tuple(np.round(np.arange(0.5, 0.951, 0.05), 2).tolist())
CENTROID_BUDGET_MM = 3.0
IGNORE_IOA = 0.5


def _flat(masks: NDArray[np.bool_] | Sequence[NDArray[np.bool_]], hw: int) -> NDArray[np.float32]:
    if len(masks) == 0:
        return np.zeros((0, hw), dtype=np.float32)
    return np.stack([np.asarray(m, dtype=bool).reshape(-1) for m in masks]).astype(np.float32)


def iou_matrix(
    pred: NDArray[np.bool_] | Sequence[NDArray[np.bool_]],
    gt: NDArray[np.bool_] | Sequence[NDArray[np.bool_]],
    hw: int,
) -> NDArray[np.float64]:
    """IoU between every prediction (rows) and GT mask (columns)."""
    p, g = _flat(pred, hw), _flat(gt, hw)
    if p.shape[0] == 0 or g.shape[0] == 0:
        return np.zeros((p.shape[0], g.shape[0]))
    inter = (p @ g.T).astype(np.float64)
    union = p.sum(1)[:, None] + g.sum(1)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)


def hungarian_match(iou: NDArray[np.float64], thr: float) -> list[tuple[int, int]]:
    """One-to-one matches (pred, gt) maximizing total IoU among pairs with IoU >= thr."""
    if iou.size == 0:
        return []
    cost = np.where(iou >= thr, -iou, 1e6)
    rows, cols = linear_sum_assignment(cost)
    return [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if iou[r, c] >= thr]


@dataclass
class FrameEval:
    """Evaluation record of one frame (compact; aggregated by :func:`aggregate`)."""

    scene: str
    frame: str
    n_gt: int
    n_pred: int
    gt_regimes: list[str]
    scores: list[float]
    iou: NDArray[np.float64]  # (n_pred, n_gt) against valid GT
    ignore_ioa: list[float]  # per prediction: area fraction inside ignore regions
    matches: dict[float, list[tuple[int, int]]]  # thr -> Hungarian pairs
    centroid_err_mm: list[float]  # per GT (NaN if unmatched at 0.5 or undefined centroid)
    centroid_err_vec_mm: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form (NaN kept as ``NaN``; match thresholds as strings)."""
        return {
            "scene": self.scene,
            "frame": self.frame,
            "n_gt": self.n_gt,
            "n_pred": self.n_pred,
            "gt_regimes": list(self.gt_regimes),
            "scores": [float(x) for x in self.scores],
            "iou": np.asarray(self.iou, dtype=np.float64).reshape(self.n_pred, self.n_gt).tolist(),
            "ignore_ioa": [float(x) for x in self.ignore_ioa],
            "matches": {str(t): [list(p) for p in m] for t, m in self.matches.items()},
            "centroid_err_mm": [float(x) for x in self.centroid_err_mm],
            "centroid_err_vec_mm": [[float(c) for c in v] for v in self.centroid_err_vec_mm],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FrameEval:
        return cls(
            scene=d["scene"],
            frame=d["frame"],
            n_gt=int(d["n_gt"]),
            n_pred=int(d["n_pred"]),
            gt_regimes=list(d["gt_regimes"]),
            scores=list(d["scores"]),
            iou=np.asarray(d["iou"], dtype=np.float64).reshape(int(d["n_pred"]), int(d["n_gt"])),
            ignore_ioa=list(d["ignore_ioa"]),
            matches={float(t): [(int(a), int(b)) for a, b in m] for t, m in d["matches"].items()},
            centroid_err_mm=list(d["centroid_err_mm"]),
            centroid_err_vec_mm=[list(v) for v in d["centroid_err_vec_mm"]],
        )


def evaluate_frame(
    *,
    scene: str,
    frame: str,
    gt_masks: Sequence[NDArray[np.bool_]],
    gt_regimes: Sequence[str],
    gt_centroids_mm: NDArray[np.float64],
    ignore_masks: Sequence[NDArray[np.bool_]],
    pred_masks: Sequence[NDArray[np.bool_]],
    pred_scores: Sequence[float],
    depth_mm: NDArray[np.floating],
    k: NDArray[np.floating],
    centroid_cfg: CentroidConfig = DEFAULT_CENTROID,
) -> FrameEval:
    """Match predictions to GT and compute per-GT 3D centroid errors for one frame.

    ``depth_mm`` is the depth map the *pipeline* uses for its prediction centroids (the clean
    frame for static runs; the stressed depth in motion runs). ``gt_centroids_mm`` come from
    the frozen manifest (GT visible mask on clean depth, same estimator).
    """
    h, w = depth_mm.shape
    hw = h * w
    if len(gt_masks) != len(gt_regimes) or len(gt_masks) != len(gt_centroids_mm):
        raise ValueError("GT masks, regimes and centroids must align")
    if len(pred_masks) != len(pred_scores):
        raise ValueError("pred masks and scores must align")
    iou = iou_matrix(pred_masks, gt_masks, hw)
    if ignore_masks:
        ign = np.any(np.stack([np.asarray(m, dtype=bool) for m in ignore_masks]), axis=0)
        ign_f = ign.reshape(-1).astype(np.float32)
        p = _flat(pred_masks, hw)
        area = np.maximum(p.sum(1), 1.0)
        ioa = ((p @ ign_f) / area).astype(np.float64).tolist() if p.shape[0] else []
    else:
        ioa = [0.0] * len(pred_masks)
    matches = {thr: hungarian_match(iou, thr) for thr in (0.5, 0.75)}
    err = [float("nan")] * len(gt_masks)
    vecs: list[list[float]] = [[float("nan")] * 3 for _ in gt_masks]
    for pi, gi in matches[0.5]:
        c = robust_centroid_mm(np.asarray(pred_masks[pi], dtype=bool), depth_mm, k, centroid_cfg)
        d = c - np.asarray(gt_centroids_mm[gi], dtype=np.float64)
        if np.all(np.isfinite(d)):
            err[gi] = float(np.linalg.norm(d))
            vecs[gi] = d.tolist()
    return FrameEval(
        scene=scene,
        frame=frame,
        n_gt=len(gt_masks),
        n_pred=len(pred_masks),
        gt_regimes=list(gt_regimes),
        scores=[float(s) for s in pred_scores],
        iou=iou,
        ignore_ioa=[float(x) for x in ioa],
        matches=matches,
        centroid_err_mm=err,
        centroid_err_vec_mm=vecs,
    )


@dataclass
class _Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: _Counts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn


def _f1(c: _Counts) -> dict[str, float | int]:
    prec = c.tp / (c.tp + c.fp) if c.tp + c.fp else 0.0
    rec = c.tp / (c.tp + c.fn) if c.tp + c.fn else 0.0
    f1 = 2 * c.tp / (2 * c.tp + c.fp + c.fn) if c.tp + c.fp + c.fn else 0.0
    return {"tp": c.tp, "fp": c.fp, "fn": c.fn, "precision": prec, "recall": rec, "f1": f1}


def frame_counts(fe: FrameEval, thr: float) -> dict[str, _Counts]:
    """TP/FP/FN overall and per regime for one frame at IoU threshold ``thr``."""
    pairs = fe.matches[thr] if thr in fe.matches else hungarian_match(fe.iou, thr)
    matched_p = {p for p, _ in pairs}
    matched_g = {g for _, g in pairs}
    out: dict[str, _Counts] = defaultdict(_Counts)
    for g, reg in enumerate(fe.gt_regimes):
        if g in matched_g:
            out[reg].tp += 1
            out["overall"].tp += 1
        else:
            out[reg].fn += 1
            out["overall"].fn += 1
    for p in range(fe.n_pred):
        if p in matched_p or fe.ignore_ioa[p] >= IGNORE_IOA:
            continue
        out["overall"].fp += 1
        if fe.n_gt and fe.iou[p].max() > 0:
            out[fe.gt_regimes[int(np.argmax(fe.iou[p]))]].fp += 1
        else:
            out["background"].fp += 1
    return out


def coco_ap(frames: Sequence[FrameEval], thr: float) -> float:
    """COCO-style AP (greedy by score, 101-point interpolation) pooled over frames."""
    recs: list[tuple[float, int]] = []
    n_gt = 0
    for fe in frames:
        n_gt += fe.n_gt
        order = np.argsort(-np.asarray(fe.scores), kind="stable")
        taken: set[int] = set()
        for p in order:
            best, best_iou = -1, thr
            for g in range(fe.n_gt):
                if g not in taken and fe.iou[p, g] >= best_iou:
                    best, best_iou = g, fe.iou[p, g]
            if best >= 0:
                taken.add(best)
                recs.append((fe.scores[p], 1))
            elif fe.ignore_ioa[p] < IGNORE_IOA:
                recs.append((fe.scores[p], 0))
    if n_gt == 0:
        return float("nan")
    if not recs:
        return 0.0
    recs.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in recs])
    fp = np.cumsum([1 - r[1] for r in recs])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, grid, side="left")
    vals = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(vals.mean())


def centroid_stats(
    errs: NDArray[np.float64], scenes: Sequence[str], seed: int
) -> dict[str, object]:
    if errs.size == 0:
        return {"n": 0}
    return {
        "n": int(errs.size),
        "p50_mm": float(np.percentile(errs, 50)),
        "p95_mm": float(np.percentile(errs, 95)),
        "p95_bootstrap": cluster_bootstrap(errs, scenes, percentile_stat(95), seed=seed),
        "p99_mm": float(np.percentile(errs, 99)),
        "max_mm": float(errs.max()),
        "mean_mm": float(errs.mean()),
        "frac_le_3mm": float((errs <= CENTROID_BUDGET_MM).mean()),
    }


def _f1_bootstrap(
    per_scene: dict[str, _Counts], *, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    keys = sorted(per_scene)
    arr = np.array([[per_scene[k].tp, per_scene[k].fp, per_scene[k].fn] for k in keys], float)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        s = arr[rng.integers(0, len(keys), size=len(keys))].sum(0)
        denom = 2 * s[0] + s[1] + s[2]
        reps[b] = 2 * s[0] / denom if denom else 0.0
    return {
        "ci95_low": float(np.percentile(reps, 2.5)),
        "ci95_high": float(np.percentile(reps, 97.5)),
    }


def aggregate(frames: Sequence[FrameEval], *, seed: int = 0) -> dict[str, object]:
    """Overall and per-regime metrics with scene-cluster bootstrap intervals."""
    out: dict[str, object] = {"n_frames": len(frames), "n_scenes": len({f.scene for f in frames})}
    groups = ("overall", *REGIMES)
    for thr, tag in ((0.5, "f1_at_50"), (0.75, "f1_at_75")):
        totals: dict[str, _Counts] = defaultdict(_Counts)
        per_scene: dict[str, dict[str, _Counts]] = defaultdict(lambda: defaultdict(_Counts))
        for fe in frames:
            for key, c in frame_counts(fe, thr).items():
                totals[key].add(c)
                per_scene[key][fe.scene].add(c)
        block: dict[str, object] = {}
        for gname in groups:
            entry: dict[str, object] = dict(_f1(totals[gname]))
            if per_scene[gname]:
                entry["f1_scene_bootstrap"] = _f1_bootstrap(dict(per_scene[gname]), seed=seed)
            block[gname] = entry
        block["background_fp"] = totals["background"].fp
        out[tag] = block
    out["map_50_95"] = float(np.nanmean([coco_ap(frames, t) for t in AP_THRESHOLDS]))
    out["ap_50"] = coco_ap(frames, 0.5)
    out["ap_75"] = coco_ap(frames, 0.75)
    ious: dict[str, list[float]] = defaultdict(list)
    errs: dict[str, list[float]] = defaultdict(list)
    err_scenes: dict[str, list[str]] = defaultdict(list)
    undefined = 0
    for fe in frames:
        for p, g in fe.matches[0.5]:
            reg = fe.gt_regimes[g]
            for key in ("overall", reg):
                ious[key].append(float(fe.iou[p, g]))
            e = fe.centroid_err_mm[g]
            if np.isfinite(e):
                for key in ("overall", reg):
                    errs[key].append(e)
                    err_scenes[key].append(fe.scene)
            else:
                undefined += 1
    out["mean_matched_iou"] = {g: float(np.mean(ious[g])) if ious[g] else None for g in groups}
    out["centroid_3d"] = {
        g: centroid_stats(np.asarray(errs[g]), err_scenes[g], seed) for g in groups
    }
    out["centroid_undefined_matches"] = undefined
    n_gt = {g: int(sum(r == g for fe in frames for r in fe.gt_regimes)) for g in REGIMES}
    n_gt["overall"] = int(sum(fe.n_gt for fe in frames))
    out["n_gt"] = n_gt
    out["n_pred"] = int(sum(fe.n_pred for fe in frames))
    return out
