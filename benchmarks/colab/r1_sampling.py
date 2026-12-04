"""Gate R1 warp-sampling sensitivity check (``val_tune`` only; risk response in brief rgbd-r1).

Question: do the R1 conclusions depend on the resampling used by the compensation unwarp?
For ``N_FRAMES`` ``val_tune`` frames spread evenly over its scenes, the depth-prompted SAM 2.1
Teacher is run on the two screen cells under ``none`` and under ``per_row`` with bilinear and
nearest-neighbour unwarp. The moving image itself is always rendered the same way (bilinear
with exposure blur), so only the compensation sampling differs. Reports motion-only and vs-GT
centroid summaries and paired ``nearest - bilinear`` bootstrap differences. ``test_eval`` is
never read, and nothing here selects a configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_baselines as r0  # noqa: E402

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig  # noqa: E402
from rgbd_lab.data.stress import motion_params, validate_stress_lock  # noqa: E402
from rgbd_lab.eval import aggregate  # noqa: E402
from rgbd_lab.eval.metrics import FrameEval  # noqa: E402
from rgbd_lab.stress.metrics import motion_centroid_summary, paired_mode_comparison  # noqa: E402
from rgbd_lab.stress.replay import fuse_rgb, moving_rgb  # noqa: E402

REPO = r0.REPO
N_FRAMES = 60
CELLS = ("v150_t16.7", "v250_t33.3")
VARIANTS = ("none", "per_row_bilinear", "per_row_nearest")


def spread(frames: list[r0.Frame], n: int) -> list[r0.Frame]:
    """``n`` frames evenly spaced over the lock order (covers every val_tune scene)."""
    if len(frames) <= n:
        return frames
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return [frames[i] for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", default=str(REPO / "benchmarks/frozen/rgbd-eval-v1.lock.json"))
    ap.add_argument("--stress", default=str(REPO / "benchmarks/frozen/motion-stress-v1.lock.json"))
    ap.add_argument("--root", default="/content/data/tless")
    ap.add_argument("--r0-out", default=str(REPO / "artifacts/r0"))
    ap.add_argument("--out", default="/content/out/r1")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N frames")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    r0.DEVICE, r0.LIMIT = args.device, args.limit
    if args.device == "cpu" or args.limit:
        print("DRY RUN / DEBUG SUBSET: results are not evidence", flush=True)
    lock = json.loads(Path(args.lock).read_text())
    stress = json.loads(Path(args.stress).read_text())
    validate_stress_lock(stress, lock)
    t0 = time.perf_counter()

    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from rgbd_lab.baselines.teacher_sam2 import (
        autocast_ctx,
        predict_prompted,
        prompt_points_from_masks,
    )

    if r0.on_cuda():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dcfg = DepthBaselineConfig(
        **json.loads((Path(args.r0_out) / "depth_baseline_tuning_val.json").read_text())["chosen"][
            "config"
        ]
    )
    model, sam_info = r0.load_sam2()
    predictor = SAM2ImagePredictor(model)
    blur = float(stress["config"]["blur_max_step_px"])
    entries = {(f["scene"], f["im_id"]): f for f in stress["frames"]["val_tune"]}
    frames = spread(r0.load_frames(lock, Path(args.root), "val_tune"), N_FRAMES)

    def segment(img: np.ndarray, b: np.ndarray, p: np.ndarray) -> tuple[list[Any], list[float]]:
        with autocast_ctx():
            predictor.set_image(img)
            return predict_prompted(predictor, b, p)

    static: list[FrameEval] = []
    moving: dict[str, dict[str, list[FrameEval]]] = {c: {v: [] for v in VARIANTS} for c in CELLS}
    for i, fr in enumerate(frames):
        rgb, depth = fr.rgb(), fr.depth()
        b, p = prompt_points_from_masks(r0.run_depth(depth, fr.cam, dcfg).masks.cpu().numpy())
        static.append(r0.eval_frame(fr, *segment(rgb, b, p), depth))
        entry = entries[(fr.rec["scene"], fr.rec["im_id"])]
        for cell in CELLS:
            true = motion_params(stress, entry, cell, estimated=False)
            est = motion_params(stress, entry, cell, estimated=True)
            mov = moving_rgb(rgb, depth, fr.cam, true, blur_max_step_px=blur, device=r0.DEVICE)
            fuse = partial(fuse_rgb, mov, depth, fr.cam, estimated=est, true_params=true)
            imgs = {
                "none": mov,
                "per_row_bilinear": fuse(mode="per_row", device=r0.DEVICE),
                "per_row_nearest": fuse(mode="per_row", device=r0.DEVICE, nearest=True),
            }
            for v, img in imgs.items():
                moving[cell][v].append(r0.eval_frame(fr, *segment(img, b, p), depth))
        if i % 20 == 0:
            print(f"sampling {i}/{len(frames)}", flush=True)

    result: dict[str, Any] = r0.base_record(Path(args.lock).resolve(), lock)
    result.update(
        {
            "split": "val_tune",
            "purpose": "warp-sampling sensitivity (risk check); selects nothing",
            "method": "sam2_depth_prompted",
            "teacher": sam_info,
            "stress_lock_content_sha256": stress["content_sha256"],
            "frames": [fr.key for fr in frames],
            "n_frames": len(frames),
            "cells": {},
        }
    )
    for cell in CELLS:
        ev = moving[cell]
        result["cells"][cell] = {
            "variants": {
                v: {
                    "f1_at_50": aggregate(ev[v])["f1_at_50"],
                    "centroid_vs_gt": aggregate(ev[v])["centroid_3d"],
                    "motion_only": motion_centroid_summary(static, ev[v]),
                }
                for v in VARIANTS
            },
            "nearest_minus_bilinear": {
                ref: paired_mode_comparison(
                    ev["per_row_nearest"], ev["per_row_bilinear"], ref=ref, static=static
                )
                for ref in ("gt", "motion")
            },
        }
    r0.write(Path(args.out), "sampling_check_val.json", result)
    print(f"STAGE_DONE sampling {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
