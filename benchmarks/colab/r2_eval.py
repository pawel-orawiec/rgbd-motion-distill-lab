"""Gate R2 Phase 3: score the students (spec R2 §6).

Stages:

* ``val`` - every arm's selected checkpoint on the shared validation set (clean ``val_tune`` +
  one uncompensated motion draw each, the PNGs that training validated on). Picks each arm's
  score threshold (overall F1@0.5 on that set; ties go to the lower one), applies the size
  rule to ``student_static`` on the clean frames, and freezes the checkpoints by SHA-256 in
  ``val_students.json``. ``test_eval`` is never read.
* ``sweep`` - ONE-TIME ``test_eval`` scoring of the frozen checkpoints, guarded by
  ``test_eval_marker.json``: the static frame and every ``motion-stress-v1`` cell under modes
  ``none``, ``frame`` and ``per_row``, with the R1 synthesis and unwarp (same seeds, same
  estimated calibration). The height channel comes from the recorded global-shutter depth, as
  in R1. Each prediction is timed with synchronized events (Rule 1). One JSON line per frame
  in ``r2_sweep.jsonl`` (R1 format; resumable).
* ``report`` - CPU: per-arm stress reports, paired comparisons against the other arm, the
  depth baseline and the depth-prompted Teacher (from the committed R1 sweep, hash-checked),
  latency, and the pre-registered H2/H3 verdicts.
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
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_baselines as r0  # noqa: E402

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig  # noqa: E402
from rgbd_lab.baselines.edge_candidates import rfdetr_class_agnostic  # noqa: E402
from rgbd_lab.data.bop import sha256_file  # noqa: E402
from rgbd_lab.data.stress import STATIC_CELL, motion_params, validate_stress_lock  # noqa: E402
from rgbd_lab.distill.dataset import ANN_FILE, ARMS, VALID_DIR  # noqa: E402
from rgbd_lab.distill.height import height_channel  # noqa: E402
from rgbd_lab.distill.scoring import (  # noqa: E402
    H3_CELLS,
    RAW_THRESHOLD,
    TUNE_THRESHOLDS,
    choose_threshold,
    h2_verdict,
    h3_verdict,
    one_time_guard,
    size_rule,
)
from rgbd_lab.eval import aggregate  # noqa: E402
from rgbd_lab.eval.metrics import FrameEval  # noqa: E402
from rgbd_lab.eval.timing import MIN_WARMUP, latency_summary  # noqa: E402
from rgbd_lab.stress.metrics import paired_f1_comparison, paired_mode_comparison  # noqa: E402
from rgbd_lab.stress.replay import FusionMode, fuse_rgb, moving_rgb  # noqa: E402
from rgbd_lab.stress.report import STATIC_MODE, load_lines, method_report  # noqa: E402

REPO = r0.REPO
MODES: tuple[FusionMode, ...] = ("none", "frame", "per_row")
R1_TEACHER = "sam2_depth_prompted"
R1_CONTROL = "depth_geometric"


def depth_config(r0_out: Path) -> tuple[DepthBaselineConfig, float]:
    tuned = json.loads((r0_out / "depth_baseline_tuning_val.json").read_text())
    return DepthBaselineConfig(**tuned["chosen"]["config"]), float(tuned["chosen"]["f1_at_50"])


def load_student(path: Path) -> tuple[Any, dict[str, Any]]:
    """The vendor's optimized FP32 predictor for one trained 4-channel checkpoint."""
    import rfdetr

    model = rfdetr.RFDETRSegNano.from_checkpoint(str(path))
    if model.model_config.num_channels != 4:
        raise RuntimeError(f"{path} is not a 4-channel student")
    compiled = r0.on_cuda()
    predictor = model.inference(compile=compiled, batch_size=1, dtype=torch.float32)
    info = {
        "checkpoint": str(path.name),
        "checkpoint_sha256": sha256_file(path),
        "class": "RFDETRSegNano",
        "num_channels": 4,
        "resolution": int(model.model_config.resolution),
        "rfdetr_version": getattr(rfdetr, "__version__", None),
        "inference_path": "from_checkpoint -> inference(compile=True, batch_size=1, float32)"
        if compiled
        else "from_checkpoint -> inference(compile=False) (CPU dry run only)",
    }
    return predictor, info


def predict(model: Any, img: np.ndarray, thr: float) -> tuple[list[np.ndarray], list[float]]:
    return rfdetr_class_agnostic(
        model.predict(img, threshold=thr, include_source_image=False), threshold=thr
    )


def ckpt_path(args: argparse.Namespace, arm: str) -> Path:
    return Path(args.runs) / arm / "checkpoint_best_total.pth"


# ----------------------------------------------------------------------------- val


def stage_val(args: argparse.Namespace, lock: dict[str, Any]) -> None:
    root, out = Path(args.root), Path(args.out)
    dcfg, depth_val_f1 = depth_config(Path(args.r0_out))
    recs = {(int(f["scene"]), int(f["im_id"])): f for f in lock["splits"]["val_tune"]["frames"]}
    coco = json.loads((Path(args.data) / VALID_DIR / ANN_FILE).read_text())
    images = coco["images"][: 2 * args.limit] if args.limit else coco["images"]
    frames = [r0.Frame(root, recs[(im["scene"], im["im_id"])]) for im in images]
    result: dict[str, Any] = {"arms": {}}
    for arm in args.arms.split(","):
        model, info = load_student(ckpt_path(args, arm))
        raw = []
        for im in images:
            img = np.array(Image.open(Path(args.data) / VALID_DIR / im["file_name"]))
            raw.append(model.predict(img, threshold=RAW_THRESHOLD, include_source_image=False))
        rows, evals_at = [], {}
        for thr in TUNE_THRESHOLDS:
            evs = []
            for fr, det in zip(frames, raw, strict=True):
                m, s = rfdetr_class_agnostic(det, threshold=thr)
                evs.append(r0.eval_frame(fr, m, s, fr.depth()))
            evals_at[thr] = evs
            f1: Any = aggregate(evs)["f1_at_50"]
            rows.append({"threshold": thr, "f1_at_50": float(f1["overall"]["f1"])})
        thr = choose_threshold(rows)
        evs = evals_at[thr]
        by_tag = {
            tag: aggregate([e for e, im in zip(evs, images, strict=True) if im["tag"] == tag])
            for tag in ("clean", "m0")
        }
        result["arms"][arm] = {
            "model": info,
            "grid": rows,
            "chosen_threshold": thr,
            "clean": by_tag["clean"],
            "motion_m0": by_tag["m0"],
        }
        print(f"val {arm} thr={thr} rows={rows}", flush=True)
    if "student_static" in result["arms"]:
        f1c: Any = result["arms"]["student_static"]["clean"]["f1_at_50"]
        result["size_rule"] = size_rule(float(f1c["overall"]["f1"]), depth_val_f1)
    rec = r0.base_record(Path(args.lock), lock)
    rec.update(
        {
            "split": "val_tune",
            "objective": "overall F1@0.5, validation set (clean + motion draw); ties -> lower",
            "debug_limit": args.limit,
            **result,
            "frozen_checkpoints": {
                a: v["model"]["checkpoint_sha256"] for a, v in result["arms"].items()
            },
        }
    )
    r0.write(out, "val_students.json", rec)
    if result.get("size_rule", {}).get("switch_to_small"):
        print("SIZE_RULE_SMALL", flush=True)


# ----------------------------------------------------------------------------- sweep


def stage_sweep(args: argparse.Namespace, lock: dict[str, Any], stress: dict[str, Any]) -> None:
    root, out = Path(args.root), Path(args.out)
    val = json.loads((out / "val_students.json").read_text())
    if not args.limit:
        if val.get("debug_limit"):
            raise SystemExit("thresholds came from a debug-limited val run")
        if val.get("size_rule", {}).get("switch_to_small"):
            raise SystemExit("size rule requires Small; Nano checkpoints are not scored")
    arms = list(val["frozen_checkpoints"])
    models: dict[str, Any] = {}
    for arm in arms:
        model, info = load_student(ckpt_path(args, arm))
        if info["checkpoint_sha256"] != val["frozen_checkpoints"][arm]:
            raise SystemExit(f"{arm}: checkpoint differs from the frozen one")
        models[arm] = model
    if args.split == "test_eval" and not args.limit:
        one_time_guard(out / "test_eval_marker.json", val["frozen_checkpoints"])
    thr = {a: float(val["arms"][a]["chosen_threshold"]) for a in arms}
    if r0.on_cuda():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dcfg, _ = depth_config(Path(args.r0_out))
    cells = [c["cell_id"] for c in stress["cells"]]
    blur_step = float(stress["config"]["blur_max_step_px"])
    entries = {(f["scene"], f["im_id"]): f for f in stress["frames"][args.split]}
    sweep_path = out / ("r2_sweep.jsonl" if args.split == "test_eval" else "r2_sweep_val.jsonl")
    done = {ln["frame"] for ln in load_lines(sweep_path)} if sweep_path.exists() else set()

    def run_frame(fr: r0.Frame, entry: dict[str, Any] | None) -> dict[str, Any]:
        rgb, depth = fr.rgb(), fr.depth()
        h, ms_h = r0.timed(lambda: height_channel(torch.from_numpy(depth), fr.cam, dcfg))
        evals: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in arms}
        timing: dict[str, dict[str, dict[str, float]]] = {"height": {STATIC_CELL: {"all": ms_h}}}
        timing.update({"unwarp": {}, **{f"predict_{a}": {} for a in arms}})
        inputs: list[tuple[str, str, np.ndarray]] = [(STATIC_CELL, STATIC_MODE, rgb)]
        moving = [c for c in cells if c != STATIC_CELL] if entry is not None else []
        for cell in moving:
            assert entry is not None
            true = motion_params(stress, entry, cell, estimated=False)
            est = motion_params(stress, entry, cell, estimated=True)
            mov = moving_rgb(rgb, depth, fr.cam, true, blur_max_step_px=blur_step, device=r0.DEVICE)
            for mode in MODES:
                fused, ms_u = r0.timed(
                    partial(
                        fuse_rgb,
                        mov,
                        depth,
                        fr.cam,
                        mode=mode,
                        estimated=est,
                        true_params=true,
                        device=r0.DEVICE,
                    )
                )
                timing["unwarp"].setdefault(cell, {})[mode] = ms_u
                inputs.append((cell, mode, fused))
        for c_id, m_id, img in inputs:
            x = np.dstack([img, h])
            for a in arms:
                (m, s), ms = r0.timed(partial(predict, models[a], x, thr[a]))
                timing[f"predict_{a}"].setdefault(c_id, {})[m_id] = ms
                if entry is not None:
                    evals[a].setdefault(c_id, {})[m_id] = r0.eval_frame(fr, m, s, depth).to_dict()
        return {"frame": fr.key, "scene": fr.scene, "evals": evals, "timing_ms": timing}

    warm = r0.load_frames(lock, root, "val_tune")[:MIN_WARMUP]
    for fr in warm:
        run_frame(fr, None)
    r0.sync()
    r0.reset_peak()
    frames = r0.load_frames(lock, root, args.split)
    t0, n_new = time.perf_counter(), 0
    with open(sweep_path, "a", encoding="utf-8") as fh:
        for i, fr in enumerate(frames):
            if fr.key in done:
                continue
            line = run_frame(fr, entries[(fr.rec["scene"], fr.rec["im_id"])])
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
            "split": args.split,
            "stress_lock_content_sha256": stress["content_sha256"],
            "val_students_sha256": sha256_file(out / "val_students.json"),
            "frozen_checkpoints": val["frozen_checkpoints"],
            "thresholds": thr,
            "cells": cells,
            "modes": list(MODES),
            "n_frames": len(frames),
            "warmup_frames": len(warm),
            "peak_vram_gib": None if peak is None else round(peak, 4),
            "sweep_file": sweep_path.name,
            "sweep_file_sha256": sha256_file(sweep_path),
            "debug_limit": args.limit,
        }
    )
    r0.write(out, "sweep_meta.json" if args.split == "test_eval" else "sweep_meta_val.json", meta)


# ----------------------------------------------------------------------------- report


def _evals(lines: list[dict[str, Any]], method: str, cell: str, mode: str) -> list[FrameEval]:
    return [FrameEval.from_dict(ln["evals"][method][cell][mode]) for ln in lines]


def _pair(a: list[FrameEval], b: list[FrameEval]) -> dict[str, Any]:
    return {
        "f1_overall": paired_f1_comparison(a, b),
        "f1_touching": paired_f1_comparison(a, b, group="cluttered_touching"),
        "centroid_vs_gt": paired_mode_comparison(a, b, ref="gt"),
    }


def stage_report(args: argparse.Namespace, lock: dict[str, Any], stress: dict[str, Any]) -> None:
    out = Path(args.out)
    test = args.split == "test_eval"  # val_tune: dry run of this code path, no R1 pairing
    sfx = "" if test else "_val"
    lines = load_lines(out / f"r2_sweep{sfx}.jsonl")
    meta = json.loads((out / f"sweep_meta{sfx}.json").read_text())
    split_frames = lock["splits"][args.split]["frames"]
    order = [f"{f['scene']:06d}/{f['im_id']:06d}" for f in split_frames]
    if not meta.get("debug_limit") and sorted(ln["frame"] for ln in lines) != sorted(order):
        raise SystemExit(f"sweep does not cover exactly the frozen {args.split} frames")
    pos = {k: i for i, k in enumerate(order)}
    lines.sort(key=lambda ln: pos[ln["frame"]])
    keys = [ln["frame"] for ln in lines]
    arms = list(meta["frozen_checkpoints"])
    common: dict[str, Any] = {
        "provenance_sweep": meta["provenance"],
        "lock_content_sha256": lock["content_sha256"],
        "stress_lock_content_sha256": stress["content_sha256"],
        "sweep_file_sha256": sha256_file(out / f"r2_sweep{sfx}.jsonl"),
        "split": args.split,
        "debug_limit": meta.get("debug_limit"),
    }
    r1_lines: list[dict[str, Any]] = []
    if test:
        r1_meta = json.loads((REPO / "artifacts/r1/sweep_meta.json").read_text())
        r1_path = Path(args.r1_sweep)
        if sha256_file(r1_path) != r1_meta["sweep_file_sha256"]:
            raise SystemExit("R1 sweep file does not match the committed R1 hash")
        r1 = {ln["frame"]: ln for ln in load_lines(r1_path)}
        r1_lines = [r1[k] for k in keys]
        common["r1_sweep_file_sha256"] = r1_meta["sweep_file_sha256"]
    for a in arms:
        rep = {**common, **method_report(lines, a), "threshold": meta["thresholds"][a]}
        r0.write(out, f"stress_{a}{sfx}.json", rep)
    cells = [c["cell_id"] for c in stress["cells"]]
    cm = [(STATIC_CELL, STATIC_MODE)] + [
        (c, m) for c in cells if c != STATIC_CELL for m in ("none", "per_row")
    ]
    comps: dict[str, Any] = {}
    verdicts: dict[str, Any] = {}
    if test:
        depth_static = _evals(r1_lines, R1_CONTROL, STATIC_CELL, STATIC_MODE)
        for a in arms:
            for cell, mode in cm:
                ev = _evals(lines, a, cell, mode)
                key = f"{cell}/{mode}"
                comps.setdefault(f"{a}-{R1_CONTROL}", {})[key] = _pair(ev, depth_static)
                comps.setdefault(f"{a}-{R1_TEACHER}", {})[key] = _pair(
                    ev, _evals(r1_lines, R1_TEACHER, cell, mode)
                )
        if "student_static" in arms:
            verdicts["h2"] = h2_verdict(
                _evals(lines, "student_static", STATIC_CELL, STATIC_MODE), depth_static
            )
    pair_ab = ("student_motion_aware", "student_static")
    if set(pair_ab) <= set(arms):
        comps["student_motion_aware-student_static"] = {
            f"{c}/{m}": _pair(_evals(lines, pair_ab[0], c, m), _evals(lines, pair_ab[1], c, m))
            for c, m in cm
        }
        per_arm = {
            a: {m: {c: _evals(lines, a, c, m) for c in H3_CELLS} for m in ("none", "per_row")}
            for a in pair_ab
        }
        verdicts["h3"] = h3_verdict(per_arm[pair_ab[0]], per_arm[pair_ab[1]])
    r0.write(out, f"comparisons{sfx}.json", {**common, "comparisons": comps, "verdicts": verdicts})
    warm = int(meta["warmup_frames"])
    timing = {
        "platform": meta["provenance"].get("platform"),
        "warmup_frames": warm,
        "peak_vram_gib": meta["peak_vram_gib"],
        "scope": "batch 1, FP32, vendor compiled predictor; RGB+height input already on host",
        "height_channel": latency_summary(
            [ln["timing_ms"]["height"][STATIC_CELL]["all"] for ln in lines], warmup=warm
        ),
        **{
            f"predict_{a}": latency_summary(
                [
                    ms
                    for ln in lines
                    for modes in ln["timing_ms"][f"predict_{a}"].values()
                    for ms in modes.values()
                ],
                warmup=warm,
            )
            for a in arms
        },
    }
    r0.write(out, f"student_timing{sfx}.json", {**common, **timing})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["val", "sweep", "report"])
    ap.add_argument("--lock", default=str(REPO / "benchmarks/frozen/rgbd-eval-v1.lock.json"))
    ap.add_argument("--stress", default=str(REPO / "benchmarks/frozen/motion-stress-v1.lock.json"))
    ap.add_argument("--root", default="/content/data/tless")
    ap.add_argument("--r0-out", default=str(REPO / "artifacts/r0"))
    ap.add_argument("--data", default="/content/r2")
    ap.add_argument("--runs", default="/content/r2_runs")
    ap.add_argument("--out", default="/content/out/r2")
    ap.add_argument("--r1-sweep", default="/data/rgbd-motion-distill-lab/r1/r1_sweep.jsonl")
    ap.add_argument("--arms", default="student_static,student_motion_aware,student_gt_ref")
    ap.add_argument(
        "--split",
        default="test_eval",
        choices=["test_eval", "val_tune"],
        help="sweep/report: val_tune is for dry runs of the code path",
    )
    ap.add_argument("--limit", type=int, default=0, help="debug: first N frames per split")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    for a in args.arms.split(","):
        if a not in ARMS:
            ap.error(f"unknown arm {a}")
    r0.DEVICE = args.device
    r0.LIMIT = args.limit
    lock = json.loads(Path(args.lock).read_text())
    stress = json.loads(Path(args.stress).read_text())
    validate_stress_lock(stress, lock)
    if args.stage == "val":
        stage_val(args, lock)
    elif args.stage == "sweep":
        stage_sweep(args, lock, stress)
    else:
        stage_report(args, lock, stress)


if __name__ == "__main__":
    main()
