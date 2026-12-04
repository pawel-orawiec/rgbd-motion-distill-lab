"""Gate R1 conveyor-motion sweep on a Colab GPU (L4 for timing), plus the CPU report stage.

Stages:

* ``sweep``  - for every ``test_eval`` frame and every frozen stress cell
  (``benchmarks/frozen/motion-stress-v1.lock.json``): render the moving rolling-shutter RGB
  with the true parameters, fuse it under each mode (``none`` / ``frame`` / ``per_row`` with
  the frozen *estimated* calibration / ``oracle_per_row``), and segment it with SAM 2.1
  prompted by the depth-baseline components (and, as a labelled oracle ceiling, by GT boxes).
  The depth-geometric control reads only global-shutter depth, so it is evaluated once per
  frame. One JSON line per frame is appended to ``--out/r1_sweep.jsonl``; a restarted run
  skips frames already written. Rule-1 timing: 20 ``val_tune`` warm-up frames, every call
  synchronized; the unwarp step is timed on its own.
* ``report`` - CPU only: builds ``stress_<method>.json`` (static, cell × mode vs GT and
  motion-only, paired comparisons, H1 verdict) from the sweep lines.

Usage on the VM::

    python benchmarks/colab/r1_stress.py --stage sweep --root /content/data/tless \
        --r0-out /content/out/r0 --out /content/out/r1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_baselines as r0  # noqa: E402

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig  # noqa: E402
from rgbd_lab.data.bop import load_mask, sha256_file  # noqa: E402
from rgbd_lab.data.stress import STATIC_CELL, motion_params, validate_stress_lock  # noqa: E402
from rgbd_lab.eval.timing import MIN_WARMUP, latency_summary  # noqa: E402
from rgbd_lab.stress.replay import FUSION_MODES, FusionMode, fuse_rgb, moving_rgb  # noqa: E402
from rgbd_lab.stress.report import STATIC_MODE, load_lines, method_report, timing_samples  # noqa: E402

REPO = r0.REPO
SAM_METHODS = ("sam2_depth_prompted", "oracle_sam2_gt_box_prompted")
CONTROL = "depth_geometric"


def _depth_config(r0_out: Path) -> tuple[DepthBaselineConfig, str]:
    path = r0_out / "depth_baseline_tuning_val.json"
    tuned = json.loads(path.read_text())
    return DepthBaselineConfig(**tuned["chosen"]["config"]), sha256_file(path)


def _modes(cell: str) -> tuple[str, ...]:
    return (STATIC_MODE,) if cell == STATIC_CELL else FUSION_MODES


def _fusion(mode: str) -> FusionMode:
    """The static cell is the unmodified RGB, i.e. fusion mode ``none`` at zero speed."""
    return "none" if mode == STATIC_MODE else cast(FusionMode, mode)


def stage_sweep(args: argparse.Namespace, lock: dict[str, Any], stress: dict[str, Any]) -> None:
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from rgbd_lab.baselines.teacher_sam2 import (
        autocast_ctx,
        predict_prompted,
        prompt_points_from_masks,
    )

    if r0.on_cuda():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dcfg, _ = _depth_config(Path(args.r0_out))
    model, _info = r0.load_sam2()
    predictor = SAM2ImagePredictor(model)
    cells = [c["cell_id"] for c in stress["cells"]]
    if args.cells:
        cells = [c for c in cells if c in args.cells.split(",")]
    blur_step = float(stress["config"]["blur_max_step_px"])
    entries = {
        split: {(f["scene"], f["im_id"]): f for f in stress["frames"][split]}
        for split in ("val_tune", "test_eval")
    }
    sweep_path = out / "r1_sweep.jsonl"
    done = {ln["frame"] for ln in load_lines(sweep_path)} if sweep_path.exists() else set()
    if done:
        print(f"resuming: {len(done)} frames already in {sweep_path}", flush=True)

    def encode(img: np.ndarray) -> None:
        with autocast_ctx():
            predictor.set_image(img)

    def decode(b: np.ndarray, p: np.ndarray | None) -> tuple[list[np.ndarray], list[float]]:
        with autocast_ctx():
            return predict_prompted(predictor, b, p)

    def run_frame(fr: r0.Frame, split: str, *, record: bool) -> dict[str, Any] | None:
        entry = entries[split][(fr.rec["scene"], fr.rec["im_id"])]
        rgb, depth = fr.rgb(), fr.depth()
        o, ms_depth = r0.timed(lambda: r0.run_depth(depth, fr.cam, dcfg))
        d_masks = o.masks.cpu().numpy()
        boxes_d, pts_d = prompt_points_from_masks(d_masks)
        valid = [ob for ob in fr.rec["objects"] if ob["valid"]]
        gt_masks = [load_mask(fr.root, ob["mask_visib"]) for ob in valid]
        boxes_g = (
            prompt_points_from_masks(np.stack(gt_masks))[0]
            if gt_masks
            else np.zeros((0, 4), np.float32)
        )
        evals: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in SAM_METHODS}
        timing: dict[str, dict[str, dict[str, float]]] = {
            k: {} for k in ("synthesis", "unwarp", "encoder", "decode_depth", "decode_gt")
        }
        for cell in cells:
            true = motion_params(stress, entry, cell, estimated=False)
            est = motion_params(stress, entry, cell, estimated=True)
            mov, ms_syn = r0.timed(
                partial(
                    moving_rgb,
                    rgb,
                    depth,
                    fr.cam,
                    true,
                    blur_max_step_px=blur_step,
                    device=r0.DEVICE,
                )
            )
            timing["synthesis"].setdefault(cell, {})["all"] = ms_syn
            for mode in _modes(cell):
                fused, ms_unwarp = r0.timed(
                    partial(
                        fuse_rgb,
                        mov,
                        depth,
                        fr.cam,
                        mode=_fusion(mode),
                        estimated=est,
                        true_params=true,
                        device=r0.DEVICE,
                    )
                )
                _, ms_enc = r0.timed(partial(encode, fused))
                (md, sd), ms_dd = r0.timed(partial(decode, boxes_d, pts_d))
                (mg, sg), ms_dg = r0.timed(partial(decode, boxes_g, None))
                for seg, ms in (
                    ("unwarp", ms_unwarp),
                    ("encoder", ms_enc),
                    ("decode_depth", ms_dd),
                    ("decode_gt", ms_dg),
                ):
                    timing[seg].setdefault(cell, {})[mode] = ms
                if record:
                    evals["sam2_depth_prompted"].setdefault(cell, {})[mode] = r0.eval_frame(
                        fr, md, sd, depth
                    ).to_dict()
                    evals["oracle_sam2_gt_box_prompted"].setdefault(cell, {})[mode] = r0.eval_frame(
                        fr, mg, sg, depth
                    ).to_dict()
        if not record:
            return None
        ctrl = r0.eval_frame(fr, list(d_masks), o.scores.cpu().numpy().tolist(), depth)
        evals[CONTROL] = {STATIC_CELL: {STATIC_MODE: ctrl.to_dict()}}
        timing["depth_baseline"] = {STATIC_CELL: {STATIC_MODE: ms_depth}}
        return {"frame": fr.key, "scene": fr.scene, "evals": evals, "timing_ms": timing}

    warm = r0.load_frames(lock, root, "val_tune")[:MIN_WARMUP]
    for fr in warm:
        run_frame(fr, "val_tune", record=False)
    r0.sync()
    r0.reset_peak()
    frames = r0.load_frames(lock, root, "test_eval")
    t0 = time.perf_counter()
    n_new = 0
    with open(sweep_path, "a", encoding="utf-8") as fh:
        for i, fr in enumerate(frames):
            if fr.key in done:
                continue
            line = run_frame(fr, "test_eval", record=True)
            fh.write(json.dumps(line, allow_nan=True) + "\n")
            fh.flush()
            n_new += 1
            if i % 25 == 0:
                rate = (time.perf_counter() - t0) / n_new
                print(f"sweep {i}/{len(frames)} {rate:.1f} s/frame", flush=True)
            if n_new % 50 == 0:
                print(f"CHECKPOINT {sweep_path}", flush=True)
    peak = r0.peak_gib()
    meta = r0.base_record(Path(args.lock).resolve(), lock)
    meta.update(
        {
            "stage": "sweep",
            "stress_lock_file_sha256": sha256_file(Path(args.stress).resolve()),
            "stress_lock_content_sha256": stress["content_sha256"],
            "cells": cells,
            "n_frames": len(frames),
            "warmup_frames": len(warm),
            "peak_vram_gib": None if peak is None else round(peak, 4),
            "sweep_file": sweep_path.name,
            "sweep_file_sha256": sha256_file(sweep_path),
        }
    )
    r0.write(out, "sweep_meta.json", meta)


def stage_report(args: argparse.Namespace, lock: dict[str, Any], stress: dict[str, Any]) -> None:
    out = Path(args.out)
    sweep_path = out / "r1_sweep.jsonl"
    lines = load_lines(sweep_path)
    meta = json.loads((out / "sweep_meta.json").read_text())
    order = [f"{f['scene']:06d}/{f['im_id']:06d}" for f in lock["splits"]["test_eval"]["frames"]]
    if not args.limit and sorted(ln["frame"] for ln in lines) != sorted(order):
        raise SystemExit("sweep does not cover exactly the frozen test_eval frames")
    common = {
        "provenance_sweep": meta["provenance"],
        "lock_content_sha256": lock["content_sha256"],
        "stress_lock_content_sha256": stress["content_sha256"],
        "sweep_file_sha256": sha256_file(sweep_path),
        "split": "test_eval",
    }
    for method in (*SAM_METHODS, CONTROL):
        rep: dict[str, Any] = dict(common)
        if method == CONTROL:
            from rgbd_lab.eval.metrics import FrameEval, aggregate

            evs = [
                FrameEval.from_dict(ln["evals"][CONTROL][STATIC_CELL][STATIC_MODE]) for ln in lines
            ]
            rep.update(
                {
                    "method": CONTROL,
                    "motion_immune": True,
                    "note": "reads only global-shutter depth at t = 0; identical in every cell",
                    "static": aggregate(evs),
                }
            )
        else:
            rep.update(
                method_report(
                    lines,
                    method,
                    frame_order=[o for o in order if o in {ln["frame"] for ln in lines}],
                )
            )
            rep["uses_gt_at_inference"] = method.startswith("oracle")
        r0.write(out, f"stress_{method}.json", rep)
    timing = {
        "platform": meta["provenance"].get("platform"),
        "warmup_frames": meta["warmup_frames"],
        "peak_vram_gib": meta["peak_vram_gib"],
        "unwarp_per_row": latency_summary(
            timing_samples(lines, "unwarp", ["per_row"]), warmup=meta["warmup_frames"]
        ),
        "unwarp_frame": latency_summary(
            timing_samples(lines, "unwarp", ["frame"]), warmup=meta["warmup_frames"]
        ),
        "sam2_encoder": latency_summary(
            timing_samples(lines, "encoder", FUSION_MODES), warmup=meta["warmup_frames"]
        ),
        "sam2_decode_depth_prompts": latency_summary(
            timing_samples(lines, "decode_depth", FUSION_MODES), warmup=meta["warmup_frames"]
        ),
    }
    r0.write(out, "stress_timing.json", {**common, **timing})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["sweep", "report"])
    ap.add_argument("--lock", default=str(REPO / "benchmarks/frozen/rgbd-eval-v1.lock.json"))
    ap.add_argument("--stress", default=str(REPO / "benchmarks/frozen/motion-stress-v1.lock.json"))
    ap.add_argument("--root", default="/content/data/tless")
    ap.add_argument("--r0-out", default=str(REPO / "artifacts/r0"))
    ap.add_argument("--out", default="/content/out/r1")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N frames per split")
    ap.add_argument("--cells", default="", help="debug: comma-separated subset of cell ids")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    r0.DEVICE, r0.LIMIT = args.device, args.limit
    if args.device == "cpu" and args.stage == "sweep":
        print("CPU DRY RUN: logic check only, timings are not evidence", flush=True)
    if (args.limit or args.cells) and args.stage == "sweep":
        print("DEBUG SUBSET: results are not evidence", flush=True)
    lock = json.loads(Path(args.lock).read_text())
    stress = json.loads(Path(args.stress).read_text())
    validate_stress_lock(stress, lock)
    t0 = time.perf_counter()
    if args.stage == "sweep":
        stage_sweep(args, lock, stress)
    else:
        stage_report(args, lock, stress)
    print(f"STAGE_DONE {args.stage} {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
