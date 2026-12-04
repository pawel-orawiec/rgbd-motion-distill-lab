"""Gate R2 Phase 1 on a Colab GPU: Teacher choice, Teacher labels and the three arms' datasets.

Stages (spec ``docs/specs/r2-distillation-and-motion-training.md`` §3-§5):

* ``teacher_val`` - both SAM 2.1 Teachers (AMG + depth filter; depth-prompted) on clean
  ``val_tune``, scored against GT with the R0 evaluator. The rule fixed in the spec picks the
  labeller: AMG unless its ``val_tune`` F1@0.5 is lower. Writes ``teacher_choice_val.json``.
  ``test_eval`` is never read.
* ``label`` - the chosen Teacher labels every ``train_distill`` frame (clean, static) after the
  frame's SHA-256 check. One JSON line per frame in ``labels/scene_<id>.jsonl``; a restarted
  run skips frames already written. Ends with ``label_manifest.json`` (SHA-256 per file and
  of the set).
* ``build`` - renders the shared validation set and each arm's training set in RF-DETR's COCO
  layout and writes ``dataset_manifest.json``.

Usage on the VM::

    python benchmarks/colab/r2_data.py --stage teacher_val --root /content/data/tless \
        --out /content/r2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_baselines as r0  # noqa: E402

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig  # noqa: E402
from rgbd_lab.data.bop import sha256_file  # noqa: E402
from rgbd_lab.distill.dataset import (  # noqa: E402
    ARMS,
    build_train_arm,
    build_valid,
    done_label_keys,
    label_line,
    label_manifest,
    labels_path,
    read_labels,
    sort_label_files,
)
from rgbd_lab.distill.draws import DEFAULT_DRAW  # noqa: E402
from rgbd_lab.distill.frames import train_frames, val_frames  # noqa: E402
from rgbd_lab.eval import aggregate  # noqa: E402
from rgbd_lab.physics.camera import Camera  # noqa: E402

REPO = r0.REPO
TEACHERS = ("sam2_amg_depth_filter", "sam2_depth_prompted")
DEFAULT_TEACHER = TEACHERS[0]
K_PER_FRAME = 4

Segmenter = Callable[[np.ndarray, np.ndarray, Camera], tuple[list[np.ndarray], list[float]]]


def depth_config(r0_out: Path) -> tuple[DepthBaselineConfig, str]:
    path = r0_out / "depth_baseline_tuning_val.json"
    tuned = json.loads(path.read_text())
    return DepthBaselineConfig(**tuned["chosen"]["config"]), sha256_file(path)


def record(args: argparse.Namespace, lock: dict[str, Any], split: str) -> dict[str, Any]:
    rec = r0.base_record(Path(args.lock), lock)
    rec["split"] = split
    rec["debug_limit"] = args.limit
    return rec


def teachers(dcfg: DepthBaselineConfig) -> tuple[dict[str, Segmenter], dict[str, Any]]:
    """Both SAM 2.1 Teachers exactly as configured in R0."""
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from rgbd_lab.baselines.teacher_sam2 import (
        AmgConfig,
        amg_masks,
        autocast_ctx,
        depth_filter_and_dedupe,
        make_amg,
        predict_prompted,
        prompt_points_from_masks,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    acfg = AmgConfig(height_min_mm=dcfg.height_min_mm)
    model, info = r0.load_sam2()
    amg = make_amg(model, acfg)
    predictor = SAM2ImagePredictor(model)

    def amg_fn(
        rgb: np.ndarray, depth: np.ndarray, cam: Camera
    ) -> tuple[list[np.ndarray], list[float]]:
        o = r0.run_depth(depth, cam, dcfg)
        with autocast_ctx():
            m, s = amg_masks(amg, rgb)
        return depth_filter_and_dedupe(m, s, o.height_mm.cpu().numpy(), depth > 0, acfg)

    def prompted_fn(
        rgb: np.ndarray, depth: np.ndarray, cam: Camera
    ) -> tuple[list[np.ndarray], list[float]]:
        o = r0.run_depth(depth, cam, dcfg)
        b, p = prompt_points_from_masks(o.masks.cpu().numpy())
        with autocast_ctx():
            predictor.set_image(rgb)
            return predict_prompted(predictor, b, p)

    info = {
        **info,
        "amg_config": acfg.as_dict(),
        "depth_baseline_config": dcfg.as_dict(),
    }
    return {TEACHERS[0]: amg_fn, TEACHERS[1]: prompted_fn}, info


# ----------------------------------------------------------------------------- stages


def stage_teacher_val(args: argparse.Namespace, lock: dict[str, Any]) -> None:
    dcfg, tune_sha = depth_config(Path(args.r0_out))
    fns, info = teachers(dcfg)
    frames = r0.load_frames(lock, Path(args.root), "val_tune")
    t0 = time.perf_counter()
    evals: dict[str, list[Any]] = {name: [] for name in fns}
    for i, fr in enumerate(frames):
        rgb, depth = fr.rgb(), fr.depth()
        for name, fn in fns.items():
            masks, scores = fn(rgb, depth, fr.cam)
            evals[name].append(r0.eval_frame(fr, masks, scores, depth))
        if i % 50 == 0:
            print(f"teacher_val {i}/{len(frames)}", flush=True)
    metrics = {name: aggregate(ev) for name, ev in evals.items()}
    f1 = {name: float(m["f1_at_50"]["overall"]["f1"]) for name, m in metrics.items()}  # type: ignore[index]
    chosen = TEACHERS[1] if f1[TEACHERS[0]] < f1[TEACHERS[1]] else TEACHERS[0]
    rec = record(args, lock, "val_tune")
    rec.update(
        {
            "rule": (
                f"{DEFAULT_TEACHER} labels train_distill unless its val_tune F1@0.5 is lower "
                f"than {TEACHERS[1]}'s (spec R2 §3, fixed before the run)"
            ),
            "f1_at_50": f1,
            "chosen": chosen,
            "teacher": info,
            "depth_tuning_file_sha256": tune_sha,
            "metrics": metrics,
            "n_frames": len(frames),
            "seconds": round(time.perf_counter() - t0, 1),
        }
    )
    r0.write(Path(args.out), "teacher_choice_val.json", rec)
    print("TEACHER_CHOSEN", chosen, json.dumps(f1), flush=True)


def stage_label(args: argparse.Namespace, lock: dict[str, Any]) -> None:
    out = Path(args.out)
    choice = json.loads((out / "teacher_choice_val.json").read_text())
    chosen = choice["chosen"]
    dcfg, _ = depth_config(Path(args.r0_out))
    fns, info = teachers(dcfg)
    fn = fns[chosen]
    frames = train_frames(lock, Path(args.root))
    if args.limit:
        frames = frames[: args.limit]
    done = done_label_keys(out)
    todo = [fr for fr in frames if (fr.scene, fr.im_id) not in done]
    print(f"label: {len(frames)} frames, {len(done)} already labelled", flush=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for i, fr in enumerate(todo):
        fr.verify()
        masks, scores = fn(fr.rgb(), fr.depth(), fr.cam)
        with open(labels_path(out, fr.scene), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(label_line(fr.scene, fr.im_id, masks, scores)) + "\n")
        if i % 100 == 0:
            rate = (time.perf_counter() - t0) / (i + 1)
            print(f"label {i}/{len(todo)} n={len(masks)} {rate:.2f} s/frame", flush=True)
    sort_label_files(out)
    rec = record(args, lock, "train_distill")
    rec.update(
        {
            "teacher_method": chosen,
            "teacher_choice_file_sha256": sha256_file(out / "teacher_choice_val.json"),
            "teacher": info,
            "frames_input": "clean, static train_distill RGB + recorded depth (SHA-256 checked)",
            "mask_format": "COCO uncompressed RLE on the 720x540 depth grid",
            **label_manifest(out, [(fr.scene, fr.im_id) for fr in frames]),
            "seconds_this_run": round(time.perf_counter() - t0, 1),
        }
    )
    r0.write(out, "label_manifest.json", rec)


def stage_build(args: argparse.Namespace, lock: dict[str, Any]) -> None:
    out = Path(args.out)
    dcfg, tune_sha = depth_config(Path(args.r0_out))
    min_visib = float(lock["regime_rules"]["min_valid_visib_fract"])
    sha = str(lock["content_sha256"])
    t0 = time.perf_counter()

    def progress(tag: str) -> Callable[[int, int], None]:
        def cb(i: int, n: int) -> None:
            if i % 200 == 0 or i == n:
                print(f"build {tag} {i}/{n} {time.perf_counter() - t0:.0f} s", flush=True)

        return cb

    vf = val_frames(lock, Path(args.root))
    if args.limit:
        vf = vf[: args.limit]
    splits: dict[str, Any] = {
        "valid": build_valid(
            out, vf, sha, dcfg, min_visib, device=args.device, progress=progress("valid")
        )
    }
    arms = [a for a in args.arms.split(",") if a]
    labels = read_labels(out) if any(ARMS[a].labels == "teacher" for a in arms) else None
    tf = train_frames(lock, Path(args.root)) if arms else []
    if args.limit:
        tf = tf[: args.limit]
    for a in arms:  # student_static before student_gt_ref, which links to its images
        splits[a] = build_train_arm(
            out,
            ARMS[a],
            tf,
            K_PER_FRAME,
            sha,
            dcfg,
            min_visib,
            labels,
            device=args.device,
            progress=progress(a),
        )
    rec = record(args, lock, "train_distill+val_tune")
    rec.update(
        {
            "k_per_frame": K_PER_FRAME,
            "draw_config": DEFAULT_DRAW.__dict__,
            "depth_tuning_file_sha256": tune_sha,
            "label_manifest_sha256": sha256_file(out / "label_manifest.json")
            if (out / "label_manifest.json").exists()
            else None,
            "splits": splits,
            "vendor_test_folder": "symlink to valid/ (the vendor trainer requires one); "
            "test_eval is never rendered",
            "seconds": round(time.perf_counter() - t0, 1),
        }
    )
    r0.write(out, "dataset_manifest.json", rec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["teacher_val", "label", "build"])
    ap.add_argument("--lock", default=str(REPO / "benchmarks/frozen/rgbd-eval-v1.lock.json"))
    ap.add_argument("--root", default="/content/data/tless")
    ap.add_argument("--r0-out", default=str(REPO / "artifacts/r0"))
    ap.add_argument("--out", default="/content/r2")
    ap.add_argument("--arms", default="student_static,student_motion_aware,student_gt_ref")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N frames per split")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    r0.DEVICE = args.device
    r0.LIMIT = args.limit
    lock = json.loads(Path(args.lock).read_text())
    if lock.get("content_sha256") is None:
        raise ValueError("lockfile without content hash")
    {"teacher_val": stage_teacher_val, "label": stage_label, "build": stage_build}[args.stage](
        args, lock
    )


if __name__ == "__main__":
    main()
