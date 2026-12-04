"""Build and validate the frozen scene-disjoint lockfile ``rgbd-eval-v1.lock.json``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rgbd_lab.data.bop import (
    BopScene,
    load_depth_mm,
    load_mask,
    sha256_file,
    sha256_json,
    support_plane_from_pose,
)
from rgbd_lab.data.regimes import DEFAULT_RULES, RegimeRules, backproject_mask, tag_objects
from rgbd_lab.data.splits import SPLITS, SplitRule, assign_splits, scene_families, select_frames
from rgbd_lab.eval.centroid import DEFAULT_CENTROID, CentroidConfig, robust_centroid_mm

SCHEMA = "rgbd-eval-lock/v1"
SPLIT_DIR = "test_primesense"


def _r(x: float, nd: int = 3) -> float:
    return round(float(x), nd)


def _frame_record(
    root: Path,
    scene: BopScene,
    im_id: int,
    *,
    detailed: bool,
    rules: RegimeRules,
    centroid_cfg: CentroidConfig,
) -> dict[str, Any]:
    cam = scene.camera()[str(im_id)]
    rec: dict[str, Any] = {
        "scene": scene.scene_id,
        "im_id": im_id,
        "elev": int(cam["elev"]),
        "rgb": scene.rgb_rel(im_id),
        "rgb_sha256": sha256_file(root / scene.rgb_rel(im_id)),
        "depth": scene.depth_rel(im_id),
        "depth_sha256": sha256_file(root / scene.depth_rel(im_id)),
    }
    if not detailed:
        return rec
    k = np.asarray(cam["cam_K"], dtype=np.float64).reshape(3, 3)
    depth = load_depth_mm(root, scene.depth_rel(im_id), float(cam["depth_scale"]))
    plane = support_plane_from_pose(cam)
    gts = scene.gt()[str(im_id)]
    infos = scene.gt_info()[str(im_id)]
    masks = [load_mask(root, scene.mask_visib_rel(im_id, i)) for i in range(len(gts))]
    tags = tag_objects(masks, depth, k, plane, rules)
    objects = []
    for i, (gt, info, tag) in enumerate(zip(gts, infos, tags, strict=True)):
        valid = float(info["visib_fract"]) >= rules.min_valid_visib_fract
        cent = robust_centroid_mm(masks[i], depth, k, centroid_cfg)
        objects.append(
            {
                "gt_idx": i,
                "obj_id": int(gt["obj_id"]),
                "valid": valid,
                "visib_fract": _r(info["visib_fract"], 4),
                "px_visib": int(info["px_count_visib"]),
                "mask_visib": scene.mask_visib_rel(im_id, i),
                "mask_visib_sha256": sha256_file(root / scene.mask_visib_rel(im_id, i)),
                "centroid_mm": [_r(c) for c in cent] if np.all(np.isfinite(cent)) else None,
                "pose_t_mm": [_r(c) for c in gt["cam_t_m2c"]],
                **tag,
            }
        )
    anymask = np.any(np.stack(masks), axis=0) if masks else np.zeros(depth.shape, bool)
    bg = (depth > 0) & ~anymask
    bg_pts = backproject_mask(bg, depth, k)
    bg_h = bg_pts @ plane[:3] + plane[3]
    near = np.linalg.norm(bg_pts - bg_pts.mean(0), axis=1) < 200.0 if len(bg_pts) else bg_h > 0
    rec.update(
        {
            "cam_K": [float(x) for x in cam["cam_K"]],
            "depth_scale": float(cam["depth_scale"]),
            "width": int(depth.shape[1]),
            "height": int(depth.shape[0]),
            "support_plane": [float(x) for x in plane],
            "plane_bg_residual_mm": {
                "median": _r(np.median(bg_h[near])) if near.any() else None,
                "abs_p95": _r(np.percentile(np.abs(bg_h[near]), 95)) if near.any() else None,
            },
            "depth_valid_frac": _r((depth > 0).mean(), 4),
            "objects": objects,
        }
    )
    return rec


def build_lockfile(
    root: str | Path,
    scene_ids: Sequence[int],
    *,
    dataset_meta: Mapping[str, Any],
    rule: SplitRule | None = None,
    rules: RegimeRules = DEFAULT_RULES,
    centroid_cfg: CentroidConfig = DEFAULT_CENTROID,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Freeze splits, frames, checksums, GT centroids and regime tags from an extracted root."""
    rule = SplitRule() if rule is None else rule
    root = Path(root)
    scenes = {sid: BopScene(root, SPLIT_DIR, sid) for sid in scene_ids}
    first = {sid: sc.gt()[str(sc.image_ids()[0])] for sid, sc in scenes.items()}
    scene_objects = {sid: [int(o["obj_id"]) for o in objs] for sid, objs in first.items()}
    assignment = assign_splits(scene_objects, rule)
    splits: dict[str, Any] = {}
    for split in SPLITS:
        frames = []
        for sid in assignment[split]:
            sc = scenes[sid]
            elev = {int(i): int(c["elev"]) for i, c in sc.camera().items()}
            for im_id in select_frames(elev, split, rule):
                frames.append(
                    _frame_record(
                        root,
                        sc,
                        im_id,
                        detailed=split != "train_distill",
                        rules=rules,
                        centroid_cfg=centroid_cfg,
                    )
                )
            if progress:
                progress(f"{split}: scene {sid} done ({len(frames)} frames)")
        splits[split] = {"scenes": assignment[split], "frames": frames}
    scene_files = {
        f"{sid:06d}": {
            name: sha256_file(sc.path / name)
            for name in ("scene_camera.json", "scene_gt.json", "scene_gt_info.json")
        }
        for sid, sc in scenes.items()
    }
    lock: dict[str, Any] = {
        "schema": SCHEMA,
        "dataset": dict(dataset_meta),
        "split_rule": rule.as_dict(),
        "scene_objects": {str(k): v for k, v in sorted(scene_objects.items())},
        "scene_families": scene_families(scene_objects),
        "regime_rules": {k: v for k, v in vars(rules).items()},
        "centroid_estimator": {"method": "mad_trimmed_mean", **vars(centroid_cfg)},
        "splits": splits,
        "scene_files_sha256": scene_files,
    }
    lock["summary"] = summarize(lock)
    lock["content_sha256"] = sha256_json(lock["splits"])
    return lock


def summarize(lock: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in SPLITS:
        frames = lock["splits"][split]["frames"]
        s: dict[str, Any] = {"scenes": len(lock["splits"][split]["scenes"]), "frames": len(frames)}
        if frames and "objects" in frames[0]:
            objs = [o for f in frames for o in f["objects"]]
            valid = [o for o in objs if o["valid"]]
            s["instances_all"] = len(objs)
            s["instances_valid"] = len(valid)
            s["instances_ignore"] = len(objs) - len(valid)
            s["regimes_valid"] = {
                r: sum(o["regime"] == r for o in valid)
                for r in ("isolated", "cluttered_touching", "thin_or_low_height")
            }
            s["centroid_undefined_valid"] = sum(o["centroid_mm"] is None for o in valid)
        out[split] = s
    return out


def split_rule_from_dict(d: Mapping[str, Any]) -> SplitRule:
    return SplitRule(
        seed=int(d["seed"]),
        low_max_objects=int(d["low_max_objects"]),
        mid_max_objects=int(d["mid_max_objects"]),
        test_per_stratum=int(d["test_per_stratum"]),
        val_per_stratum=int(d["val_per_stratum"]),
        eval_elevations=tuple(int(e) for e in d["eval_elevations"]),
        azimuth_stride=int(d["azimuth_stride"]),
    )


class LockfileError(ValueError):
    pass


def validate_lockfile(lock: Mapping[str, Any]) -> None:
    """Integrity rules enforced by the CPU tests (zero leakage, consistent selection, hashes)."""
    if lock.get("schema") != SCHEMA:
        raise LockfileError("unknown schema")
    if sha256_json(lock["splits"]) != lock["content_sha256"]:
        raise LockfileError("content_sha256 does not match splits")
    scene_sets = {s: set(lock["splits"][s]["scenes"]) for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            if scene_sets[a] & scene_sets[b]:
                raise LockfileError(f"scene leakage between {a} and {b}")
    for fam in lock["scene_families"]:
        homes = {s for s in SPLITS for sid in fam if sid in scene_sets[s]}
        if len(homes) > 1:
            raise LockfileError(f"scene family {fam} split across {homes}")
    rule = split_rule_from_dict(lock["split_rule"])
    expected = assign_splits({int(k): v for k, v in lock["scene_objects"].items()}, rule)
    if {s: sorted(scene_sets[s]) for s in SPLITS} != expected:
        raise LockfileError("split assignment does not follow the recorded rule")
    seen: set[tuple[int, int]] = set()
    paths: set[str] = set()
    for split in SPLITS:
        for f in lock["splits"][split]["frames"]:
            key = (int(f["scene"]), int(f["im_id"]))
            if key in seen:
                raise LockfileError(f"duplicate frame {key}")
            seen.add(key)
            if f["scene"] not in scene_sets[split]:
                raise LockfileError(f"frame {key} not in a scene of {split}")
            for p in (f["rgb"], f["depth"]):
                if p in paths:
                    raise LockfileError(f"duplicate path {p}")
                paths.add(p)
            if split != "train_distill" and int(f["elev"]) not in rule.eval_elevations:
                raise LockfileError(f"frame {key} outside eval elevations")
    if lock["summary"] != summarize(lock):
        raise LockfileError("summary is stale")
