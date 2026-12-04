"""Build the frozen lockfile and the metric-depth verification on a Colab VM (CPU work).

Usage (on the VM, after ``r0_fetch_data.py``)::

    python benchmarks/colab/r0_build_lock.py --root /content/data/tless --out /content/out

Outputs ``rgbd-eval-v1.lock.json`` and ``dataset_verification.json``. The verification renders
every valid GT object of a frame sample from its CAD model (``models_eval``) at the GT 6D pose
and compares the model surface depth with the sensor depth inside the GT visible mask, and
compares the GT-pose support plane with the background depth.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from rgbd_lab.data.bop import (
    load_depth_mm,
    load_mask,
    read_ply_mesh,
    render_points_zbuffer,
    sample_mesh_surface,
)
from rgbd_lab.data.manifest import build_lockfile, validate_lockfile
from rgbd_lab.data.tless import DATASET_META
from rgbd_lab.platform import collect_provenance


def verify_depth_vs_pose(
    root: Path, lock: dict[str, Any], *, stride: int, n_samples: int
) -> dict[str, Any]:
    cache: dict[int, np.ndarray] = {}
    per_obj: list[dict[str, Any]] = []
    frames = [f for s in ("val_tune", "test_eval") for f in lock["splits"][s]["frames"][::stride]]
    for f in frames:
        k = np.asarray(f["cam_K"]).reshape(3, 3)
        depth = load_depth_mm(root, f["depth"], f["depth_scale"])
        scene_gt = json.loads(
            (root / f"test_primesense/{f['scene']:06d}/scene_gt.json").read_text()
        )[str(f["im_id"])]
        for o in f["objects"]:
            if not o["valid"]:
                continue
            oid = o["obj_id"]
            if oid not in cache:
                v, fc = read_ply_mesh(root / f"models_eval/obj_{oid:06d}.ply")
                cache[oid] = sample_mesh_surface(v, fc, n_samples, seed=oid)
            gt = scene_gt[o["gt_idx"]]
            r = np.asarray(gt["cam_R_m2c"]).reshape(3, 3)
            t = np.asarray(gt["cam_t_m2c"])
            zbuf = render_points_zbuffer(cache[oid] @ r.T + t, k, depth.shape)
            mask = load_mask(root, o["mask_visib"])
            sel = mask & (zbuf > 0) & (depth > 0)
            if sel.sum() < 50:
                continue
            res = depth[sel] - zbuf[sel]
            per_obj.append(
                {
                    "scene": f["scene"],
                    "im_id": f["im_id"],
                    "gt_idx": o["gt_idx"],
                    "obj_id": oid,
                    "n_px": int(sel.sum()),
                    "median_residual_mm": float(np.median(res)),
                    "mad_mm": float(1.4826 * np.median(np.abs(res - np.median(res)))),
                    "frac_abs_le_5mm": float((np.abs(res) <= 5.0).mean()),
                }
            )
    med = np.array([p["median_residual_mm"] for p in per_obj])
    frac = np.array([p["frac_abs_le_5mm"] for p in per_obj])
    planes = [
        f["plane_bg_residual_mm"]
        for s in ("val_tune", "test_eval")
        for f in lock["splits"][s]["frames"]
        if f["plane_bg_residual_mm"]["median"] is not None
    ]
    pm = np.array([p["median"] for p in planes])
    pa = np.array([p["abs_p95"] for p in planes])
    return {
        "pose_vs_depth": {
            "frames": len(frames),
            "objects": len(per_obj),
            "model_points_per_object": n_samples,
            "median_of_median_residual_mm": float(np.median(med)),
            "p05_p95_median_residual_mm": [
                float(np.percentile(med, 5)),
                float(np.percentile(med, 95)),
            ],
            "median_abs_median_residual_mm": float(np.median(np.abs(med))),
            "median_frac_abs_le_5mm": float(np.median(frac)),
            "per_object": per_obj,
        },
        "support_plane_vs_background": {
            "frames": len(planes),
            "median_of_median_mm": float(np.median(pm)),
            "p05_p95_median_mm": [float(np.percentile(pm, 5)), float(np.percentile(pm, 95))],
            "median_abs_p95_mm": float(np.median(pa)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/data/tless")
    ap.add_argument("--out", default="/content/out")
    ap.add_argument("--verify-stride", type=int, default=9)
    ap.add_argument("--model-samples", type=int, default=200000)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    lock = build_lockfile(
        root,
        DATASET_META["scene_ids"],
        dataset_meta=DATASET_META,
        progress=lambda m: print(m, flush=True),
    )
    validate_lockfile(lock)
    t_lock = time.perf_counter() - t0
    with open(out / "rgbd-eval-v1.lock.json", "w", encoding="utf-8") as fh:
        json.dump(lock, fh, indent=None, separators=(",", ":"))
    print("LOCK_SUMMARY", json.dumps(lock["summary"]), flush=True)
    ver = verify_depth_vs_pose(root, lock, stride=args.verify_stride, n_samples=args.model_samples)
    ver["lock_content_sha256"] = lock["content_sha256"]
    ver["provenance"] = collect_provenance(use_gpu=False, repo_dir=str(Path(__file__).parents[2]))
    ver["seconds"] = {"lockfile": round(t_lock, 1), "total": round(time.perf_counter() - t0, 1)}
    with open(out / "dataset_verification.json", "w", encoding="utf-8") as fh:
        json.dump(ver, fh, indent=1)
    summary = {k: v for k, v in ver["pose_vs_depth"].items() if k != "per_object"}
    print("VERIFY_SUMMARY", json.dumps(summary), json.dumps(ver["support_plane_vs_background"]))
    print("BUILD_DONE", flush=True)


if __name__ == "__main__":
    main()
