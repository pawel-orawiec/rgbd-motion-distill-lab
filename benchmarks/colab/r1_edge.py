"""Gate R1 zero-shot edge-candidate screening on Colab (L4 for timing).

Candidates (licences in ``benchmarks/PROVENANCE.md``):

* ``evit_sam_l0`` / ``evit_sam_l1`` - EfficientViT-SAM, prompted by the depth-baseline components
  (box + interior point), the same prompts as the R0 Teacher's depth-prompted variant;
* ``rfdetr_seg_nano`` / ``rfdetr_seg_small`` - RF-DETR-Seg, class-agnostic.

Stages:

* ``tune``   - RF-DETR score threshold on static ``val_tune`` (objective: overall F1@0.5; ties go
  to the lower threshold). ``test_eval`` is never read. EfficientViT-SAM has nothing to tune.
* ``screen`` - every candidate on static ``test_eval`` with Rule-1 timing (20 ``val_tune`` warm-up
  frames, synchronized per frame), and on the frozen moving cells ``SCREEN_CELLS`` under fusion
  modes ``none`` and ``per_row`` (untimed). Writes ``edge_<candidate>.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_baselines as r0  # noqa: E402

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig  # noqa: E402
from rgbd_lab.baselines.edge_candidates import (  # noqa: E402
    EFFICIENTVIT_COMMIT,
    EFFICIENTVIT_HF_REPO,
    EFFICIENTVIT_HF_REVISION,
    EVIT_SAM,
    RFDETR_COMMIT,
    RFDETR_SEG,
    SEGMENT_ANYTHING_COMMIT,
    evit_predict_prompted,
    rfdetr_class_agnostic,
)
from rgbd_lab.baselines.teacher_sam2 import prompt_points_from_masks  # noqa: E402
from rgbd_lab.data.bop import sha256_file  # noqa: E402
from rgbd_lab.data.stress import STATIC_CELL, motion_params, validate_stress_lock  # noqa: E402
from rgbd_lab.eval import aggregate  # noqa: E402
from rgbd_lab.eval.timing import MIN_WARMUP, latency_summary  # noqa: E402
from rgbd_lab.stress.replay import FusionMode, fuse_rgb, moving_rgb  # noqa: E402
from rgbd_lab.stress.report import STATIC_MODE, method_report  # noqa: E402

REPO = r0.REPO
SCREEN_CELLS = ("v150_t16.7", "v250_t33.3")
SCREEN_MODES: tuple[FusionMode, ...] = ("none", "per_row")
TUNE_THRESHOLDS = tuple(round(0.05 * k, 2) for k in range(1, 15))  # 0.05 .. 0.70
RAW_THRESHOLD = 0.05  # RF-DETR is run once at this floor; tuned thresholds filter its output

Segmenter = Callable[[np.ndarray, np.ndarray, np.ndarray | None], tuple[list[Any], list[float]]]


def _md5(path: str) -> str:
    h = hashlib.md5()  # noqa: S324 - upstream integrity hash, not security
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _fetch_evit(fname: str) -> str:
    local = os.environ.get("EVIT_CKPT_DIR")
    if local:
        return str(Path(local) / fname)
    from huggingface_hub import hf_hub_download

    return str(hf_hub_download(EFFICIENTVIT_HF_REPO, fname, revision=EFFICIENTVIT_HF_REVISION))


def load_evit(key: str) -> tuple[Segmenter, dict[str, Any]]:
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model

    ck = EVIT_SAM[key]
    path = _fetch_evit(ck.filename)
    digest = sha256_file(Path(path))
    if digest != ck.sha256:
        raise RuntimeError(f"{key} checkpoint SHA-256 mismatch: {digest}")
    model = create_efficientvit_sam_model(ck.name, pretrained=True, weight_url=path)
    model = model.to(r0.DEVICE).eval()
    predictor = EfficientViTSamPredictor(model)

    @torch.inference_mode()
    def seg(
        rgb: np.ndarray, boxes: np.ndarray, pts: np.ndarray | None
    ) -> tuple[list[Any], list[float]]:
        predictor.set_image(rgb)
        return evit_predict_prompted(predictor, boxes, pts)

    info = {
        "family": "EfficientViT-SAM",
        "licence": "Apache-2.0 (weights and code)",
        "hf_repo": EFFICIENTVIT_HF_REPO,
        "hf_revision": EFFICIENTVIT_HF_REVISION,
        "checkpoint": ck.filename,
        "checkpoint_sha256": digest,
        "code_commit": EFFICIENTVIT_COMMIT,
        "segment_anything_commit": SEGMENT_ANYTHING_COMMIT,
        "prompts": "depth-baseline components: box + interior point (as R0 sam2_depth_prompted)",
        "precision": "fp32 weights, TF32 matmul on CUDA (no autocast; quantization is R3)",
    }
    return seg, info


def load_rfdetr(key: str) -> tuple[Any, dict[str, Any]]:
    """The vendor's optimized FP32 predictor (CUDA: compiled, cudagraph backend)."""
    import rfdetr

    ck = RFDETR_SEG[key]
    model = getattr(rfdetr, ck.cls_name)(device=r0.DEVICE)
    weights = Path(str(model.model_config.pretrain_weights))
    digest = sha256_file(weights)
    if digest != ck.sha256 or _md5(str(weights)) != ck.md5:
        raise RuntimeError(f"{key} weights hash mismatch: sha256 {digest}")
    compiled = r0.on_cuda()
    predictor = model.inference(compile=compiled, batch_size=1, dtype=torch.float32)
    del model
    info = {
        "family": "RF-DETR-Seg",
        "licence": "Apache-2.0 (weights and code)",
        "class": ck.cls_name,
        "weights_url": ck.url,
        "weights_md5": ck.md5,
        "weights_sha256": digest,
        "code_commit": RFDETR_COMMIT,
        "rfdetr_version": getattr(rfdetr, "__version__", None),
        "output": "COCO-pretrained classes ignored (class-agnostic masks + confidence)",
        "inference_path": (
            "model.inference(compile=True, batch_size=1, dtype=float32), backend default "
            "(cudagraph on CUDA)"
            if compiled
            else "model.inference(compile=False) (CPU dry run only)"
        ),
        "precision": "fp32 (TF32 matmul on CUDA)",
    }
    return predictor, info


def make_runner(key: str, tuned: dict[str, Any]) -> tuple[Segmenter, dict[str, Any]]:
    """A uniform ``run(rgb, boxes, points) -> (masks, scores)`` for any candidate."""
    if key in EVIT_SAM:
        return load_evit(key)
    model, info = load_rfdetr(key)
    thr = float(tuned[key]["chosen_threshold"])
    info["threshold"] = thr
    info["threshold_source"] = "edge_tuning_val.json (val_tune)"

    def run(
        rgb: np.ndarray, _b: np.ndarray, _p: np.ndarray | None
    ) -> tuple[list[Any], list[float]]:
        return rfdetr_class_agnostic(
            model.predict(rgb, threshold=thr, include_source_image=False), threshold=thr
        )

    return run, info


def _depth_prompts(
    fr: r0.Frame, depth: np.ndarray, dcfg: DepthBaselineConfig
) -> tuple[np.ndarray, np.ndarray]:
    o = r0.run_depth(depth, fr.cam, dcfg)
    return prompt_points_from_masks(o.masks.cpu().numpy())


def stage_tune(args: argparse.Namespace, lock: dict[str, Any]) -> None:
    root, out = Path(args.root), Path(args.out)
    frames = r0.load_frames(lock, root, "val_tune")
    result: dict[str, Any] = {"split": "val_tune", "objective": "overall F1@0.5; ties -> lower"}
    for key in RFDETR_SEG:
        model, info = load_rfdetr(key)
        raw = []
        for fr in frames:
            raw.append(model.predict(fr.rgb(), threshold=RAW_THRESHOLD, include_source_image=False))
        rows = []
        for thr in TUNE_THRESHOLDS:
            evals = []
            for fr, det in zip(frames, raw, strict=True):
                m, s = rfdetr_class_agnostic(det, threshold=thr)
                evals.append(r0.eval_frame(fr, m, s, fr.depth()))
            agg = aggregate(evals)
            f1_block: Any = agg["f1_at_50"]
            cen_block: Any = agg["centroid_3d"]
            f1 = float(f1_block["overall"]["f1"])
            p95 = cen_block["overall"].get("p95_mm")
            rows.append({"threshold": thr, "f1_at_50": f1, "centroid_p95_mm": p95})
            print(f"tune {key} thr={thr} F1={f1:.3f}", flush=True)
        best = max(rows, key=lambda r: (round(r["f1_at_50"], 4), -r["threshold"]))
        result[key] = {"model": info, "grid": rows, "chosen_threshold": best["threshold"]}
    result["provenance"] = r0.base_record(Path(args.lock).resolve(), lock)["provenance"]
    result["n_frames"] = len(frames)
    r0.write(out, "edge_tuning_val.json", result)


def stage_screen(args: argparse.Namespace, lock: dict[str, Any], stress: dict[str, Any]) -> None:
    root, out = Path(args.root), Path(args.out)
    tuned = json.loads((out / "edge_tuning_val.json").read_text())
    dcfg = DepthBaselineConfig(
        **json.loads((Path(args.r0_out) / "depth_baseline_tuning_val.json").read_text())["chosen"][
            "config"
        ]
    )
    cands = [c for c in (*EVIT_SAM, *RFDETR_SEG) if not args.only or c in args.only.split(",")]
    entries = {
        s: {(f["scene"], f["im_id"]): f for f in stress["frames"][s]}
        for s in ("val_tune", "test_eval")
    }
    blur = float(stress["config"]["blur_max_step_px"])
    warm = r0.load_frames(lock, root, "val_tune")[:MIN_WARMUP]
    frames = r0.load_frames(lock, root, "test_eval")
    for key in cands:
        run, info = make_runner(key, tuned)
        for fr in warm:
            b, p = _depth_prompts(fr, fr.depth(), dcfg)
            run(fr.rgb(), b, p)
        r0.sync()
        r0.reset_peak()
        times: list[float] = []
        lines: list[dict[str, Any]] = []
        for i, fr in enumerate(frames):
            rgb, depth = fr.rgb(), fr.depth()
            b, p = _depth_prompts(fr, depth, dcfg)
            (m, s), ms = r0.timed(partial(run, rgb, b, p))
            times.append(ms)
            cells: dict[str, dict[str, Any]] = {
                STATIC_CELL: {STATIC_MODE: r0.eval_frame(fr, m, s, depth).to_dict()}
            }
            entry = entries["test_eval"][(fr.rec["scene"], fr.rec["im_id"])]
            for cell in SCREEN_CELLS:
                true = motion_params(stress, entry, cell, estimated=False)
                est = motion_params(stress, entry, cell, estimated=True)
                mov = moving_rgb(rgb, depth, fr.cam, true, blur_max_step_px=blur, device=r0.DEVICE)
                for mode in SCREEN_MODES:
                    img = fuse_rgb(
                        mov,
                        depth,
                        fr.cam,
                        mode=mode,
                        estimated=est,
                        true_params=true,
                        device=r0.DEVICE,
                    )
                    mm, ss = run(img, b, p)
                    cells.setdefault(cell, {})[mode] = r0.eval_frame(fr, mm, ss, depth).to_dict()
            lines.append({"frame": fr.key, "scene": fr.scene, "evals": {key: cells}})
            if i % 100 == 0:
                print(f"screen {key} {i}/{len(frames)} {ms:.1f} ms", flush=True)
        peak = r0.peak_gib()
        rec = r0.base_record(Path(args.lock).resolve(), lock)
        rec.update(method_report(lines, key))
        rec.update(
            {
                "candidate": key,
                "uses_gt_at_inference": False,
                "model": info,
                "stress_lock_content_sha256": stress["content_sha256"],
                "screen_cells": list(SCREEN_CELLS),
                "screen_modes": list(SCREEN_MODES),
                "timing_scope": (
                    "static test_eval: RGB array -> masks on host (EfficientViT-SAM: image "
                    "encoder + "
                    "prompt decode; depth-baseline prompts are computed outside the timed "
                    "region; "
                    "RF-DETR-Seg: package predict incl. its pre/post-processing)"
                ),
                "latency": latency_summary(
                    times, warmup=len(warm), peak_vram_gib=None if peak is None else round(peak, 4)
                ),
            }
        )
        r0.write(out, f"edge_{key}.json", rec)
        if r0.on_cuda():
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["tune", "screen"])
    ap.add_argument("--lock", default=str(REPO / "benchmarks/frozen/rgbd-eval-v1.lock.json"))
    ap.add_argument("--stress", default=str(REPO / "benchmarks/frozen/motion-stress-v1.lock.json"))
    ap.add_argument("--root", default="/content/data/tless")
    ap.add_argument("--r0-out", default=str(REPO / "artifacts/r0"))
    ap.add_argument("--out", default="/content/out/r1")
    ap.add_argument("--only", default="", help="comma-separated candidate subset")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N frames per split")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    r0.DEVICE, r0.LIMIT = args.device, args.limit
    os.environ.setdefault("RF_HOME", "/content/rfdetr_cache")
    if args.device == "cpu" or args.limit:
        print("DRY RUN / DEBUG SUBSET: results are not evidence", flush=True)
    if r0.on_cuda():  # same numerics in both stages
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    lock = json.loads(Path(args.lock).read_text())
    stress = json.loads(Path(args.stress).read_text())
    validate_stress_lock(stress, lock)
    t0 = time.perf_counter()
    if args.stage == "tune":
        stage_tune(args, lock)
    else:
        stage_screen(args, lock, stress)
    print(f"STAGE_DONE {args.stage} {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
