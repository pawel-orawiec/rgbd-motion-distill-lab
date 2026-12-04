"""Gate R0 static baselines on a Colab GPU (L4 / A100): tune on val_tune, measure on test_eval.

Stages (run in order; each writes JSON evidence to ``--out``):

* ``tune``    - depth-geometric baseline grid on ``val_tune`` (objective: overall F1@0.5;
                tie-break: lower 3D centroid p95). ``test_eval`` is never read.
* ``depth``   - chosen depth baseline on ``test_eval`` with Rule-1 timing (20 val warmup frames,
                every test frame timed with ``torch.cuda.synchronize`` at step boundaries).
* ``teacher`` - SAM 2.1 Hiera-L variants on ``test_eval``: automatic masks + depth filter,
                depth-proposal prompts, and the GT-box oracle ceiling.

Usage on the VM::

    python benchmarks/colab/r0_baselines.py --stage tune|depth|teacher \
        --lock benchmarks/frozen/rgbd-eval-v1.lock.json --root /content/data/tless
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rgbd_lab.baselines.depth_geometric import (
    DepthBaselineConfig,
    DepthBaselineOutput,
    segment_depth,
)
from rgbd_lab.data.bop import load_depth_mm, load_mask, load_rgb, sha256_file
from rgbd_lab.eval import FrameEval, aggregate, evaluate_frame, hungarian_match
from rgbd_lab.eval.timing import MIN_WARMUP, latency_summary
from rgbd_lab.physics.camera import Camera
from rgbd_lab.platform import collect_provenance

REPO = Path(__file__).resolve().parents[2]
TUNE_GRID: dict[str, list[Any]] = {
    "height_min_mm": [4.0, 6.0, 8.0, 10.0],
    "edge_jump_mm": [4.0, 6.0, 10.0],
    "erode_px": [1, 2, 4],
    "min_core_px": [100, 300],
    "merge_enclosed": [False, True],
}
SAM2_REPO_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
SAM2_HF_REPO = "facebook/sam2.1-hiera-large"
SAM2_HF_REVISION = "665f8e2ad61cf5f53d65644ff27c8ee525124610"
SAM2_CKPT = "sam2.1_hiera_large.pt"
SAM2_CKPT_SHA256 = "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"


class Frame:
    """One lockfile frame with lazily loaded inputs and GT."""

    def __init__(self, root: Path, rec: dict[str, Any]) -> None:
        self.root, self.rec = root, rec
        self.scene = f"{rec['scene']:06d}"
        self.key = f"{rec['scene']:06d}/{rec['im_id']:06d}"
        self.k = np.asarray(rec["cam_K"], dtype=np.float64).reshape(3, 3)
        self.cam = Camera.from_k(rec["cam_K"], rec["width"], rec["height"])

    def depth(self) -> np.ndarray:
        return load_depth_mm(self.root, self.rec["depth"], self.rec["depth_scale"])

    def rgb(self) -> np.ndarray:
        return load_rgb(self.root, self.rec["rgb"])

    def gt(self) -> tuple[list[np.ndarray], list[str], np.ndarray, list[np.ndarray], list[Any]]:
        valid = [o for o in self.rec["objects"] if o["valid"]]
        ign = [o for o in self.rec["objects"] if not o["valid"]]
        masks = [load_mask(self.root, o["mask_visib"]) for o in valid]
        cents = np.array(
            [o["centroid_mm"] if o["centroid_mm"] is not None else [np.nan] * 3 for o in valid],
            dtype=np.float64,
        ).reshape(-1, 3)
        ignore = [load_mask(self.root, o["mask_visib"]) for o in ign]
        return masks, [o["regime"] for o in valid], cents, ignore, valid


LIMIT = 0  # debug only: first N frames per split (never used for reported results)
GRID_LIMIT = 0


def load_frames(lock: dict[str, Any], root: Path, split: str) -> list[Frame]:
    frames = [Frame(root, r) for r in lock["splits"][split]["frames"]]
    return frames[:LIMIT] if LIMIT else frames


DEVICE = "cuda"  # "cpu" only for --dry-run logic checks; CPU timings are never reported


def on_cuda() -> bool:
    return DEVICE == "cuda"


def sync() -> None:
    if on_cuda():
        torch.cuda.synchronize()


def reset_peak() -> None:
    if on_cuda():
        torch.cuda.reset_peak_memory_stats()


def peak_gib() -> float | None:
    return torch.cuda.max_memory_allocated() / 2**30 if on_cuda() else None


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    return out, (time.perf_counter() - t0) * 1000.0


def run_depth(depth: np.ndarray, cam: Camera, cfg: DepthBaselineConfig) -> DepthBaselineOutput:
    d = torch.from_numpy(depth).to(DEVICE)
    return segment_depth(d, cam, cfg)


def eval_frame(
    fr: Frame, masks: list[np.ndarray], scores: list[float], depth: np.ndarray
) -> FrameEval:
    gm, regs, cents, ign, _ = fr.gt()
    return evaluate_frame(
        scene=fr.scene,
        frame=fr.key,
        gt_masks=gm,
        gt_regimes=regs,
        gt_centroids_mm=cents,
        ignore_masks=ign,
        pred_masks=masks,
        pred_scores=scores,
        depth_mm=depth,
        k=fr.k,
    )


def instance_records(frames: list[Frame], evals: list[FrameEval]) -> dict[str, list[Any]]:
    cols: dict[str, list[Any]] = {
        k: [] for k in ("frame", "gt_idx", "obj_id", "regime", "matched", "iou", "centroid_err_mm")
    }
    for fr, fe in zip(frames, evals, strict=True):
        valid = [o for o in fr.rec["objects"] if o["valid"]]
        pairs = {g: p for p, g in fe.matches[0.5]}
        for g, o in enumerate(valid):
            cols["frame"].append(fr.key)
            cols["gt_idx"].append(o["gt_idx"])
            cols["obj_id"].append(o["obj_id"])
            cols["regime"].append(o["regime"])
            cols["matched"].append(g in pairs)
            cols["iou"].append(round(float(fe.iou[pairs[g], g]), 4) if g in pairs else None)
            e = fe.centroid_err_mm[g]
            cols["centroid_err_mm"].append(round(e, 4) if np.isfinite(e) else None)
    return cols


def base_record(lock_path: Path, lock: dict[str, Any]) -> dict[str, Any]:
    return {
        "provenance": collect_provenance(use_gpu=on_cuda(), repo_dir=str(REPO)),
        "lock_file": str(lock_path.relative_to(REPO))
        if lock_path.is_relative_to(REPO)
        else str(lock_path),
        "lock_file_sha256": sha256_file(lock_path),
        "lock_content_sha256": lock["content_sha256"],
        "split": "test_eval",
    }


def write(out: Path, name: str, obj: Any) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / name, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, allow_nan=True)
    print("WROTE", out / name, flush=True)


# ----------------------------------------------------------------------------- tune


def grid_configs() -> Iterator[DepthBaselineConfig]:
    keys = list(TUNE_GRID)
    for vals in itertools.product(*(TUNE_GRID[k] for k in keys)):
        kw = dict(zip(keys, vals, strict=True))
        yield replace(DepthBaselineConfig(), **kw, grow_iters=int(kw["erode_px"]) + 4)


def stage_tune(lock: dict[str, Any], root: Path, out: Path, lock_path: Path) -> None:
    frames = load_frames(lock, root, "val_tune")
    print(f"tune on {len(frames)} val_tune frames", flush=True)
    cache = []
    for fr in frames:
        gm, regs, cents, ign, _ = fr.gt()
        g = torch.from_numpy(np.stack(gm)).to(DEVICE) if gm else None
        ig = torch.from_numpy(np.any(np.stack(ign), 0)).to(DEVICE) if ign else None
        cache.append((fr, torch.from_numpy(fr.depth()).to(DEVICE), g, regs, cents, ig))
    results = []
    t0 = time.perf_counter()
    configs = list(grid_configs())
    for ci, cfg in enumerate(configs[:GRID_LIMIT] if GRID_LIMIT else configs):
        evals: list[FrameEval] = []
        for fr, d, g, regs, _cents, ig in cache:
            o = segment_depth(d, fr.cam, cfg)
            p = o.masks.flatten(1).to(torch.float16)
            n_p = p.shape[0]
            if g is not None and n_p:
                gf = g.flatten(1).to(torch.float16)
                inter = (p @ gf.T).float()
                union = p.sum(1, keepdim=True).float() + gf.sum(1)[None].float() - inter
                iou = (inter / union.clamp_min(1)).cpu().numpy().astype(np.float64)
            else:
                iou = np.zeros((n_p, len(regs)))
            if ig is not None and n_p:
                ioa = (p @ ig.flatten().to(torch.float16)).float() / p.sum(1).float().clamp_min(1)
                ioa_l = ioa.cpu().numpy().tolist()
            else:
                ioa_l = [0.0] * n_p
            evals.append(
                FrameEval(
                    scene=fr.scene,
                    frame=fr.key,
                    n_gt=len(regs),
                    n_pred=n_p,
                    gt_regimes=regs,
                    scores=o.scores.cpu().numpy().tolist(),
                    iou=iou,
                    ignore_ioa=ioa_l,
                    matches={t: hungarian_match(iou, t) for t in (0.5, 0.75)},
                    centroid_err_mm=[float("nan")] * len(regs),
                )
            )
        agg = aggregate(evals)
        f1 = agg["f1_at_50"]["overall"]  # type: ignore[index]
        results.append(
            {
                "config": cfg.as_dict(),
                "f1_at_50": f1["f1"],
                "precision": f1["precision"],
                "recall": f1["recall"],
                "map_50_95": agg["map_50_95"],
            }
        )
        print(
            f"[{ci + 1}] f1={f1['f1']:.4f} p={f1['precision']:.3f} r={f1['recall']:.3f} "
            f"{cfg.height_min_mm} {cfg.edge_jump_mm} {cfg.erode_px} {cfg.min_core_px} "
            f"({time.perf_counter() - t0:.0f}s)",
            flush=True,
        )
    results.sort(key=lambda r: -r["f1_at_50"])
    # Tie-break among configs within 0.002 F1 of the best by full val centroid p95.
    best_f1 = results[0]["f1_at_50"]
    finalists = [r for r in results if r["f1_at_50"] >= best_f1 - 0.002][:5]
    for r in finalists:
        cfg = DepthBaselineConfig(**r["config"])
        evals = []
        for fr, d, *_ in cache:
            o = segment_depth(d, fr.cam, cfg)
            masks = [m for m in o.masks.cpu().numpy()]
            evals.append(eval_frame(fr, masks, o.scores.cpu().numpy().tolist(), fr.depth()))
        agg = aggregate(evals)
        r["centroid_p95_mm"] = agg["centroid_3d"]["overall"]["p95_mm"]  # type: ignore[index]
    finalists.sort(key=lambda r: (-round(r["f1_at_50"], 3), r["centroid_p95_mm"]))
    chosen = finalists[0]
    rec = base_record(lock_path, lock)
    rec.update(
        {
            "split": "val_tune",
            "objective": "max overall F1@0.5 on val_tune; "
            "tie-break (within 0.002 F1) lower 3D centroid p95",
            "grid": TUNE_GRID,
            "n_configs": len(results),
            "n_frames": len(frames),
            "chosen": chosen,
            "finalists": finalists,
            "all_results": results,
            "seconds": round(time.perf_counter() - t0, 1),
        }
    )
    write(out, "depth_baseline_tuning_val.json", rec)


# ----------------------------------------------------------------------------- depth


def stage_depth(lock: dict[str, Any], root: Path, out: Path, lock_path: Path) -> None:
    tuned = json.loads((out / "depth_baseline_tuning_val.json").read_text())
    cfg = DepthBaselineConfig(**tuned["chosen"]["config"])
    warm = load_frames(lock, root, "val_tune")[:MIN_WARMUP]
    frames = load_frames(lock, root, "test_eval")
    for fr in warm:
        run_depth(fr.depth(), fr.cam, cfg)
    sync()
    reset_peak()
    times, evals, iters = [], [], []
    for i, fr in enumerate(frames):
        depth = fr.depth()
        o, ms = timed(lambda: run_depth(depth, fr.cam, cfg))  # noqa: B023
        times.append(ms)
        iters.append(o.cc_iterations)
        evals.append(
            eval_frame(fr, list(o.masks.cpu().numpy()), o.scores.cpu().numpy().tolist(), depth)
        )
        if i % 100 == 0:
            print(f"depth {i}/{len(frames)} {ms:.2f} ms", flush=True)
    peak = peak_gib()
    rec = base_record(lock_path, lock)
    rec.update(
        {
            "method": "depth_geometric",
            "uses_gt_at_inference": False,
            "config": cfg.as_dict(),
            "config_source": "artifacts/r0/depth_baseline_tuning_val.json (val_tune grid search)",
            "timing_scope": "host depth array -> H2D copy -> plane, height map, components, "
            "regrowth; "
            "masks stay on GPU (D2H and evaluation excluded)",
            "latency": latency_summary(
                times, warmup=len(warm), peak_vram_gib=None if peak is None else round(peak, 4)
            ),
            "cc_iterations": {"median": float(np.median(iters)), "max": int(np.max(iters))},
            "metrics": aggregate(evals),
        }
    )
    write(out, "baseline_depth_geometric.json", rec)
    write(out, "instances_depth_geometric.json", instance_records(frames, evals))


# ----------------------------------------------------------------------------- teacher


def load_sam2() -> tuple[Any, dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    from rgbd_lab.baselines.teacher_sam2 import build_sam2

    ckpt = hf_hub_download(SAM2_HF_REPO, SAM2_CKPT, revision=SAM2_HF_REVISION)
    digest = sha256_file(ckpt)
    if digest != SAM2_CKPT_SHA256:
        raise RuntimeError(f"SAM 2.1 checkpoint SHA-256 mismatch: {digest}")
    model = build_sam2(SAM2_CONFIG, ckpt, device=DEVICE)
    import sam2

    info = {
        "model": "SAM 2.1 Hiera-Large",
        "licence": "Apache-2.0",
        "hf_repo": SAM2_HF_REPO,
        "hf_revision": SAM2_HF_REVISION,
        "checkpoint": SAM2_CKPT,
        "checkpoint_sha256": digest,
        "code_repo": "https://github.com/facebookresearch/sam2",
        "code_commit": SAM2_REPO_COMMIT,
        "sam2_module_path": str(Path(sam2.__file__).parent),
        "config": SAM2_CONFIG,
        "precision": "bfloat16 autocast (official SAM 2 image-predictor setting), TF32 matmul",
    }
    return model, info


def stage_teacher(lock: dict[str, Any], root: Path, out: Path, lock_path: Path) -> None:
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
    tuned = json.loads((out / "depth_baseline_tuning_val.json").read_text())
    dcfg = DepthBaselineConfig(**tuned["chosen"]["config"])
    acfg = AmgConfig(height_min_mm=dcfg.height_min_mm)
    model, info = load_sam2()
    amg = make_amg(model, acfg)
    predictor = SAM2ImagePredictor(model)
    warm = load_frames(lock, root, "val_tune")[:MIN_WARMUP]
    frames = load_frames(lock, root, "test_eval")

    # Pass A: automatic mask generation + depth filter.
    def amg_pipeline(
        rgb: np.ndarray, depth: np.ndarray, cam: Camera
    ) -> tuple[list[np.ndarray], list[float]]:
        o = run_depth(depth, cam, dcfg)
        h = o.height_mm.cpu().numpy()
        with autocast_ctx():
            m, s = amg_masks(amg, rgb)
        return depth_filter_and_dedupe(m, s, h, depth > 0, acfg)

    for fr in warm:
        amg_pipeline(fr.rgb(), fr.depth(), fr.cam)
    sync()
    reset_peak()
    t_amg, ev_amg, n_raw = [], [], []
    for i, fr in enumerate(frames):
        rgb, depth = fr.rgb(), fr.depth()
        (masks, scores), ms = timed(lambda: amg_pipeline(rgb, depth, fr.cam))  # noqa: B023
        t_amg.append(ms)
        n_raw.append(len(masks))
        ev_amg.append(eval_frame(fr, masks, scores, depth))
        if i % 50 == 0:
            print(f"amg {i}/{len(frames)} {ms:.1f} ms n={len(masks)}", flush=True)
    peak_amg = peak_gib()

    # Pass B: shared image embedding, depth-proposal prompts and GT-box oracle prompts.
    def encode(rgb: np.ndarray) -> None:
        with autocast_ctx():
            predictor.set_image(rgb)

    def decode(boxes: np.ndarray, pts: np.ndarray | None) -> tuple[list[np.ndarray], list[float]]:
        with autocast_ctx():
            return predict_prompted(predictor, boxes, pts)

    for fr in warm:
        rgb, depth = fr.rgb(), fr.depth()
        o = run_depth(depth, fr.cam, dcfg)
        encode(rgb)
        b, p = prompt_points_from_masks(o.masks.cpu().numpy())
        decode(b, p)
    sync()
    reset_peak()
    t_dep, t_enc, t_dec_d, t_dec_g = [], [], [], []
    ev_dp, ev_gt = [], []
    for i, fr in enumerate(frames):
        rgb, depth = fr.rgb(), fr.depth()
        o, ms_dep = timed(lambda: run_depth(depth, fr.cam, dcfg))  # noqa: B023
        _, ms_enc = timed(lambda: encode(rgb))  # noqa: B023

        def depth_prompts() -> tuple[list[np.ndarray], list[float]]:
            b, p = prompt_points_from_masks(o.masks.cpu().numpy())  # noqa: B023
            return decode(b, p)

        (m_d, s_d), ms_dd = timed(depth_prompts)
        valid = [ob for ob in fr.rec["objects"] if ob["valid"]]
        gt_masks = [load_mask(fr.root, ob["mask_visib"]) for ob in valid]
        boxes = (
            prompt_points_from_masks(np.stack(gt_masks))[0]
            if gt_masks
            else np.zeros((0, 4), np.float32)
        )
        (m_g, s_g), ms_dg = timed(lambda: decode(boxes, None))  # noqa: B023
        t_dep.append(ms_dep)
        t_enc.append(ms_enc)
        t_dec_d.append(ms_dd)
        t_dec_g.append(ms_dg)
        ev_dp.append(eval_frame(fr, m_d, s_d, depth))
        ev_gt.append(eval_frame(fr, m_g, s_g, depth))
        if i % 100 == 0:
            print(f"prompted {i}/{len(frames)} enc {ms_enc:.1f} ms", flush=True)
    peak_b = peak_gib()
    a_dep, a_enc = np.array(t_dep), np.array(t_enc)
    variants = [
        (
            "sam2_amg_depth_filter",
            False,
            ev_amg,
            t_amg,
            peak_amg,
            "depth plane + SAM 2.1 automatic mask generation (32x32 grid) + depth filter "
            "+ mask NMS",
            {"amg": acfg.as_dict(), "depth_plane_config": dcfg.as_dict()},
        ),
        (
            "sam2_depth_prompted",
            False,
            ev_dp,
            (a_dep + a_enc + np.array(t_dec_d)).tolist(),
            peak_b,
            "depth baseline components -> box + centre-point prompts -> SAM 2.1 single-mask decode "
            "(sum of synchronized segments: depth baseline + image encoder + prompt decode)",
            {"depth_baseline_config": dcfg.as_dict()},
        ),
        (
            "oracle_sam2_gt_box_prompted",
            True,
            ev_gt,
            (a_enc + np.array(t_dec_g)).tolist(),
            peak_b,
            "ORACLE CEILING: GT visible boxes as prompts -> SAM 2.1 single-mask decode "
            "(image encoder + decode); uses test labels, not a deployable baseline",
            {},
        ),
    ]
    for name, uses_gt, evals, times, peak, scope, cfgs in variants:
        rec = base_record(lock_path, lock)
        rec.update(
            {
                "method": name,
                "uses_gt_at_inference": uses_gt,
                "teacher": info,
                "config": cfgs,
                "timing_scope": scope,
                "latency": latency_summary(
                    times, warmup=len(warm), peak_vram_gib=None if peak is None else round(peak, 4)
                ),
                "metrics": aggregate(evals),
                "n_frames_evaluated": len(frames),
            }
        )
        if name == "sam2_amg_depth_filter":
            rec["kept_masks_per_frame"] = {"mean": float(np.mean(n_raw)), "max": int(np.max(n_raw))}
        if name != "sam2_amg_depth_filter":
            rec["segment_latency_ms"] = {
                "depth_baseline_p50": float(np.median(a_dep)),
                "image_encoder_p50": float(np.median(a_enc)),
                "decode_depth_prompts_p50": float(np.median(t_dec_d)),
                "decode_gt_boxes_p50": float(np.median(t_dec_g)),
            }
        write(out, f"baseline_{name}.json", rec)
        write(out, f"instances_{name}.json", instance_records(frames, evals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["tune", "depth", "teacher"])
    ap.add_argument("--lock", default=str(REPO / "benchmarks/frozen/rgbd-eval-v1.lock.json"))
    ap.add_argument("--root", default="/content/data/tless")
    ap.add_argument("--out", default="/content/out/r0")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N frames per split")
    ap.add_argument("--grid-limit", type=int, default=0, help="debug: first N tuning configs")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    global DEVICE, LIMIT, GRID_LIMIT
    DEVICE, LIMIT, GRID_LIMIT = args.device, args.limit, args.grid_limit
    if DEVICE == "cpu":
        print("CPU DRY RUN: logic check only, timings are not evidence", flush=True)
    lock_path = Path(args.lock).resolve()
    lock = json.loads(lock_path.read_text())
    root, out = Path(args.root), Path(args.out)
    t0 = time.perf_counter()
    if args.stage == "tune":
        stage_tune(lock, root, out, lock_path)
    elif args.stage == "depth":
        stage_depth(lock, root, out, lock_path)
    else:
        stage_teacher(lock, root, out, lock_path)
    print(f"STAGE_DONE {args.stage} {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
