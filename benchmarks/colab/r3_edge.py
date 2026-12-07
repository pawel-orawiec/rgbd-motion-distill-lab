"""Gate R3: edge optimisation, ONNX parity, fused Triton pre-processing, VLM crop stress.

Spec: ``docs/specs/r3-edge-optimization-and-vlm-stress.md``. Stages:

* ``val`` (L4) - on ``val_tune`` only: per-stage profile of the frame pipeline, fused-kernel
  parity against the PyTorch reference and the R2 path, every precision/compiler variant of
  the frozen ``student_motion_aware`` (numerical parity, accuracy, end-to-end timing), the
  pre-registered selection, and the selection marker that guards ``test_eval``.
* ``test`` (L4) - ONE-TIME ``test_eval`` record of every variant, static plus ``v200_*`` and
  ``v250_*`` under per-row correction, and the H4 verdict for the selected variant.
* ``vlm`` (L4) - System 2 crop stress with the pinned Qwen3-VL-2B-Instruct.
* ``roofline`` - timing only (``val_tune``) for the L4 vs. A100 comparison.

All timings are batch 1 with explicit synchronisation at stage boundaries (Rule 1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_baselines as r0  # noqa: E402

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig, fit_support_plane  # noqa: E402
from rgbd_lab.baselines.edge_candidates import rfdetr_class_agnostic  # noqa: E402
from rgbd_lab.data.bop import sha256_file  # noqa: E402
from rgbd_lab.data.stress import STATIC_CELL, motion_params, validate_stress_lock  # noqa: E402
from rgbd_lab.distill.draws import draw_sample, render_rgbh  # noqa: E402
from rgbd_lab.distill.frames import train_frames  # noqa: E402
from rgbd_lab.distill.height import height_channel  # noqa: E402
from rgbd_lab.distill.scoring import one_time_guard  # noqa: E402
from rgbd_lab.edge.isolation import merge_lines, parity_stats, top_scores  # noqa: E402
from rgbd_lab.edge.prep import (  # noqa: E402
    DEFAULT_ROW_ITERS,
    VENDOR_MEANS,
    VENDOR_STDS,
    fused_prep,
    fused_prep_levels,
    kernel_parity,
    robust_centroids,
    student_batch,
)
from rgbd_lab.edge.selection import (  # noqa: E402
    REFERENCES,
    accuracy_check,
    h4_verdict,
    passes_all,
    select_variant,
)
from rgbd_lab.eval.metrics import FrameEval  # noqa: E402
from rgbd_lab.eval.timing import MIN_WARMUP, latency_summary  # noqa: E402
from rgbd_lab.physics.motion import MotionParams  # noqa: E402
from rgbd_lab.stress.replay import fuse_rgb, moving_rgb  # noqa: E402

REPO = r0.REPO
ARM = "student_motion_aware"
THRESHOLD = 0.45  # frozen in R2 (artifacts/r2/val_students.json)
VAL_CONDS = (("v000", "static"), ("v200_t33.3", "per_row"), ("v250_t33.3", "per_row"))
TEST_CONDS = (
    ("v000", "static"),
    ("v200_t16.7", "per_row"),
    ("v200_t33.3", "per_row"),
    ("v250_t16.7", "per_row"),
    ("v250_t33.3", "per_row"),
)
H4_CONDS = ("v000/static", "v200_t33.3/per_row", "v250_t33.3/per_row")
VARIANTS = (
    "fp32_vendor",
    "fp32_eager",
    "bf16_eager",
    "bf16_compile",
    "bf16_inductor",
    "fp8_l4",
    "fp8_l4_mixed",
    "int8_ptq",
    "int8_ptq_mixed",
    "onnx_ort",
    "int8_qdq_onnx",
)
NOT_SELECTABLE = {"int8_qdq_onnx": "accuracy record for the TensorRT path (spec R3 §3)"}
HEAD_MODULES = ("class_embed", "bbox_embed", "segmentation_head", "enc_out")
N_CALIB = 256
CALIB_TAG = "r3-calib-v1"
N_PARITY = 64
TOP_K = 20  # order-free parity on the top query scores
N_DEVICE_CHECK = 8  # warm-up frames (x 3 conditions) for the device-path exact-match check
PIPELINE = {
    "timed": "S1 plane .. S7 centroids copied to the host, synchronised",
    "predict": "vendor prepare + forward + postprocess with masks kept on the device for "
    "variants that pass device_path_check; otherwise vendor predict() with its host copy",
    "not_timed": "copying full-resolution masks to the host for scoring",
}
ISOLATION = (
    "one CUDA process per variant (--stage worker): variants built together in one process "
    "changed each other's outputs (spec R3 decision log); the fingerprint is each variant's "
    "top query scores on one fixed static val_tune frame, before warm-up, and its change after "
    "the sweep"
)
BLOCK = 1024


# ----------------------------------------------------------------------------- variants


@dataclass
class Variant:
    name: str
    predictor: Any
    info: dict[str, Any]
    onnx_path: Path | None = None
    raw: Callable[[torch.Tensor], list[np.ndarray]] | None = field(default=None, repr=False)
    device_path: bool = False  # set by device_path_check after an exact-match check

    def predict(self, x: torch.Tensor) -> tuple[list[np.ndarray], list[float]]:
        det = self.predictor.predict(x, threshold=THRESHOLD, include_source_image=False)
        return rfdetr_class_agnostic(det, threshold=THRESHOLD)

    def predict_device(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The vendor's own prepare, forward and postprocess, with the masks left on the device.

        With one float threshold the vendor decode keeps exactly the rows its postprocess
        already kept (``score > threshold``, same operator); the decode only copies them to the
        host as ``supervision`` objects. Empty masks are dropped as in
        ``rfdetr_class_agnostic``. Checked against :meth:`predict` by ``device_path_check``.
        """
        from rfdetr._prediction.core import _prepare_batch

        with torch.inference_mode():  # as the vendor's _predict_batch
            prep = _prepare_batch(
                self.predictor._prediction_context, x, THRESHOLD, None, None, False, None
            )
            outs = prep.context.run(prep.batch_tensor)
            res = prep.context.postprocess(
                outs, target_sizes=prep.target_sizes, score_threshold=prep.score_floor
            )[0]
            m = res["masks"]
            m = m[:, 0] if m.dim() == 4 else m
            idx = m.flatten(1).any(1).nonzero(as_tuple=True)[0]
            return m[idx], res["scores"][idx]


def _torch_raw(predictor: Any) -> Callable[[torch.Tensor], list[np.ndarray]]:
    nat = predictor._native_model

    def run(batch: torch.Tensor) -> list[np.ndarray]:
        with torch.inference_mode():
            out = nat._run_inference_batch(batch)
        return [out[k].float().cpu().numpy() for k in ("pred_boxes", "pred_logits", "pred_masks")]

    return run


def _onnx_raw(path: Path, cuda: bool) -> Callable[[torch.Tensor], list[np.ndarray]]:
    import onnxruntime as ort

    prov = ["CUDAExecutionProvider"] if cuda else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(path), providers=prov)
    name = sess.get_inputs()[0].name

    def run(batch: torch.Tensor) -> list[np.ndarray]:
        outs = sess.run(None, {name: batch.float().cpu().numpy()})
        return [np.asarray(o, dtype=np.float32) for o in outs]

    return run


def _quantize(module: torch.nn.Module, kind: str, mixed: bool) -> dict[str, Any]:
    import torchao
    from torchao.quantization import quantize_

    def ok(m: torch.nn.Module, fqn: str) -> bool:
        if not isinstance(m, torch.nn.Linear):
            return False
        if m.in_features % 16 or m.out_features % 16:
            return False
        return not (mixed and any(h in fqn for h in HEAD_MODULES))

    names = [n for n, m in module.named_modules() if ok(m, n)]
    if kind == "fp8":
        from torchao.quantization import (
            Float8DynamicActivationFloat8WeightConfig,
            PerRow,
            PerTensor,
        )

        # torchao 0.10 allows per-row scales only from SM 9.0; the L4 (SM 8.9) runs per-tensor.
        sm90 = torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (9, 0)
        gran: Any = PerRow() if sm90 else PerTensor()
        cfg: Any = Float8DynamicActivationFloat8WeightConfig(granularity=gran)
    else:
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig

        cfg = Int8DynamicActivationInt8WeightConfig()
    quantize_(module, cfg, filter_fn=ok)
    return {
        "torchao": torchao.__version__,
        "config": type(cfg).__name__,
        "granularity": type(getattr(cfg, "granularity", None)).__name__,
        "n_linear_quantized": len(names),
        "n_linear_total": sum(isinstance(m, torch.nn.Linear) for m in module.modules()),
        "kept_bf16_heads": list(HEAD_MODULES) if mixed else [],
    }


def _onnx_file(p: Path, int8: bool) -> Path:
    """The exported graph: ``*_int8.onnx`` for the quantised export, the float graph otherwise."""
    found = [p] if p.is_file() else sorted(p.rglob("*.onnx"))
    found = [f for f in found if ("int8" in f.name) == int8]
    if len(found) != 1:
        raise RuntimeError(f"expected one {'INT8' if int8 else 'float'} ONNX file under {p}")
    return found[0]


def build_variant(name: str, ckpt: Path, work: Path, calib: np.ndarray | None) -> Variant:
    import rfdetr

    cuda = r0.on_cuda()
    src = rfdetr.RFDETRSegNano.from_checkpoint(str(ckpt))
    info: dict[str, Any] = {"variant": name, "rfdetr_version": getattr(rfdetr, "__version__", None)}
    t0 = time.perf_counter()
    onnx_path: Path | None = None
    if name in ("fp32_vendor", "fp32_eager", "bf16_eager", "bf16_compile", "bf16_inductor"):
        dtype = torch.float32 if name.startswith("fp32") else torch.bfloat16
        compile_ = cuda and name in ("fp32_vendor", "bf16_compile", "bf16_inductor")
        backend = "inductor" if name == "bf16_inductor" else None
        p = src.inference(compile=compile_, batch_size=1, dtype=dtype, compile_backend=backend)
        info.update(
            {
                "dtype": str(dtype),
                "compiled": compile_,
                "backend": backend or ("cudagraph" if compile_ else "eager"),
            }
        )
        raw = _torch_raw(p)
    elif name.startswith(("fp8", "int8_ptq")):
        if name.startswith("fp8") and cuda and torch.cuda.get_device_capability(0) < (8, 9):
            raise RuntimeError("native FP8 needs SM 8.9 or newer")
        p = src.inference(compile=False, batch_size=1, dtype=torch.bfloat16)
        nat = p._native_model
        mod = nat.model.inference_model
        info["quant"] = _quantize(mod, "fp8" if name.startswith("fp8") else "int8", "mixed" in name)
        if cuda:
            mod = cast(Any, torch.compile(mod, mode="reduce-overhead", dynamic=False))
            dummy = torch.randn(1, 4, nat.model.resolution, nat.model.resolution, device="cuda")
            with torch.inference_mode():
                for _ in range(3):
                    mod(dummy.to(torch.bfloat16))
            torch.cuda.synchronize()
            nat.model.inference_model = mod
        info.update({"dtype": "torch.bfloat16 + quantized linear", "compiled": cuda})
        info["backend"] = "inductor reduce-overhead" if cuda else "eager"
        raw = _torch_raw(p)
    elif name in ("onnx_ort", "int8_qdq_onnx"):
        kw: dict[str, Any] = {}
        if name == "int8_qdq_onnx":
            if calib is None:
                raise RuntimeError("int8_qdq_onnx needs calibration data")
            kw = {"quantization": "int8", "calibration_data": calib}
        out = src.export(
            output_dir=str(work / name), format="onnx", batch_size=1, verbose=False, **kw
        )
        onnx_path = _onnx_file(Path(out), int8=name == "int8_qdq_onnx")
        import onnxruntime as ort

        ort_cuda = cuda
        try:
            p = rfdetr.RFDETRInference(onnx_path, device="cuda" if cuda else "cpu")
        except Exception as e:  # noqa: BLE001 - CUDA EP missing: accuracy on CPU, no timing
            if not cuda:
                raise
            info["cuda_ep_error"] = f"{type(e).__name__}: {e}"[:500]
            ort_cuda = False
            p = rfdetr.RFDETRInference(onnx_path, device="cpu")
        info["timing_valid"] = ort_cuda == cuda

        info.update(
            {
                "onnx_file_sha256": sha256_file(onnx_path),
                "onnxruntime": ort.__version__,
                "providers": ort.get_available_providers(),
                "device": "cuda" if ort_cuda else "cpu",
                "calibration": None
                if calib is None or name == "onnx_ort"
                else {"n": int(calib.shape[0]), "tag": CALIB_TAG, "split": "train_distill"},
            }
        )
        raw = _onnx_raw(onnx_path, ort_cuda)
    else:
        raise ValueError(name)
    info["build_seconds"] = round(time.perf_counter() - t0, 1)
    return Variant(name, p, info, onnx_path, raw)


def calibration_batch(lock: dict[str, Any], root: Path, dcfg: DepthBaselineConfig) -> np.ndarray:
    """``N_CALIB`` hash-ordered ``train_distill`` frames, even ranks clean, odd ranks R2 motion."""
    frames = train_frames(lock, root)
    frames.sort(key=lambda f: hashlib.sha256(f"{CALIB_TAG}|{f.key}".encode()).hexdigest())
    out = []
    for i, fr in enumerate(frames[:N_CALIB]):
        fr.verify()
        seed = hashlib.sha256(f"{CALIB_TAG}|{fr.key}".encode()).hexdigest()[:16]
        d = draw_sample(seed, fr.support_plane[:3], motion=bool(i % 2))
        x = render_rgbh(fr.rgb(), fr.depth(), fr.cam, d, dcfg, device=r0.DEVICE)
        out.append(student_batch(torch.from_numpy(x).permute(2, 0, 1))[0].numpy())
    return np.stack(out).astype(np.float32)


# ----------------------------------------------------------------------------- frame pipeline


def _sync() -> None:
    r0.sync()


def _now() -> float:
    _sync()
    return time.perf_counter()


def triton_prep(
    rgb: torch.Tensor,
    depth: torch.Tensor,
    cam: Any,
    plane: torch.Tensor,
    est: MotionParams | None,
    *,
    levels: bool = False,
) -> torch.Tensor:
    from rgbd_lab.edge.triton_prep import fused_prep_triton

    return fused_prep_triton(rgb, depth, cam, plane, est, block=BLOCK, levels=levels)


def plane_of(depth: torch.Tensor, cam: Any, dcfg: DepthBaselineConfig) -> torch.Tensor:
    plane, _ = fit_support_plane(cam.backproject_depth(depth), depth > 0, dcfg)
    return plane


def r2_prep(
    rgb_np: np.ndarray,
    depth_np: np.ndarray,
    cam: Any,
    est: MotionParams | None,
    true: MotionParams | None,
    dcfg: DepthBaselineConfig,
) -> np.ndarray:
    """The R2 path: ``fuse_rgb`` + ``height_channel`` with their host round-trips."""
    if est is None or true is None:
        img = rgb_np
    else:
        img = fuse_rgb(
            rgb_np, depth_np, cam, mode="per_row", estimated=est, true_params=true, device=r0.DEVICE
        )
    h = height_channel(torch.from_numpy(depth_np).to(r0.DEVICE), cam, dcfg)
    out: np.ndarray = np.dstack([img, h])
    return out


@dataclass
class Cond:
    key: str
    rgb: np.ndarray  # as captured (rolling shutter for moving cells)
    est: MotionParams | None
    true: MotionParams | None


def conditions(
    fr: r0.Frame,
    entry: dict[str, Any],
    stress: dict[str, Any],
    conds: tuple[tuple[str, str], ...],
) -> list[Cond]:
    rgb, depth = fr.rgb(), fr.depth()
    blur = float(stress["config"]["blur_max_step_px"])
    out = []
    for cell, mode in conds:
        if cell == STATIC_CELL:
            out.append(Cond(f"{cell}/{mode}", rgb, None, None))
            continue
        true = motion_params(stress, entry, cell, estimated=False)
        est = motion_params(stress, entry, cell, estimated=True)
        mov = moving_rgb(rgb, depth, fr.cam, true, blur_max_step_px=blur, device=r0.DEVICE)
        out.append(Cond(f"{cell}/{mode}", mov, est, true))
    return out


def run_e2e(
    v: Variant,
    rgb_t: torch.Tensor,
    depth_t: torch.Tensor,
    cam: Any,
    est: MotionParams | None,
    dcfg: DepthBaselineConfig,
    *,
    prep: str,
) -> tuple[tuple[list[np.ndarray], list[float]], dict[str, float]]:
    """S1-S7 for one frame with synchronised stage boundaries; returns masks and stage ms."""
    t0 = _now()
    plane = plane_of(depth_t, cam, dcfg)
    t1 = _now()
    if prep == "triton":
        x = triton_prep(rgb_t, depth_t, cam, plane, est)
    else:
        x = fused_prep(rgb_t, depth_t, cam, plane, est)
    xf = x.to(torch.float32).div_(255.0)
    t2 = _now()
    if v.device_path:
        md, sd = v.predict_device(xf)
        t3 = _now()
        if md.shape[0]:
            robust_centroids(md.to(depth_t.device), depth_t, cam).cpu()
        t4 = _now()
        # Scoring needs the masks on the host; that copy is evaluation work, after the clock.
        masks = list(md.cpu().numpy().astype(bool))
        scores = [float(x) for x in sd.float().cpu().numpy()]
    else:
        masks, scores = v.predict(xf)
        t3 = _now()
        if masks:
            m = torch.from_numpy(np.stack(masks)).to(depth_t.device)
            robust_centroids(m, depth_t, cam).cpu()
        t4 = _now()
    ms = {
        "plane": (t1 - t0) * 1e3,
        "prep": (t2 - t1) * 1e3,
        "predict": (t3 - t2) * 1e3,
        "centroids": (t4 - t3) * 1e3,
        "e2e": (t4 - t0) * 1e3,
    }
    return (masks, scores), ms


def upload(c: Cond, depth_np: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    rgb_t = torch.from_numpy(np.ascontiguousarray(c.rgb)).to(r0.DEVICE)
    depth_t = torch.from_numpy(np.asarray(depth_np, dtype=np.float32)).to(r0.DEVICE)
    return rgb_t, depth_t


# ----------------------------------------------------------------------------- shared


def load_inputs(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], Path]:
    lock_path = Path(args.lock).resolve()
    lock = json.loads(lock_path.read_text())
    stress = json.loads(Path(args.stress_lock).read_text())
    validate_stress_lock(stress, lock)
    return lock, stress, lock_path


def frozen_ckpt(args: argparse.Namespace) -> tuple[Path, str]:
    val = json.loads((REPO / "artifacts/r2/val_students.json").read_text())
    want = val["frozen_checkpoints"][ARM]
    if float(val["arms"][ARM]["chosen_threshold"]) != THRESHOLD:
        raise SystemExit("threshold differs from the R2 freeze")
    ckpt = Path(args.runs) / ARM / "checkpoint_best_total.pth"
    have = sha256_file(ckpt)
    if have != want:
        raise SystemExit(f"{ckpt}: SHA-256 {have} is not the frozen {want}")
    return ckpt, have


def depth_cfg() -> DepthBaselineConfig:
    tuned = json.loads((REPO / "artifacts/r0/depth_baseline_tuning_val.json").read_text())
    return DepthBaselineConfig(**tuned["chosen"]["config"])


def frames_for(
    lock: dict[str, Any], stress: dict[str, Any], root: Path, split: str, limit: int
) -> list[tuple[r0.Frame, dict[str, Any]]]:
    entries = {(f["scene"], f["im_id"]): f for f in stress["frames"][split]}
    frames = r0.load_frames(lock, root, split)
    if limit:
        frames = frames[:limit]
    return [(fr, entries[(fr.rec["scene"], fr.rec["im_id"])]) for fr in frames]


def latency(times: list[float], warm: int) -> dict[str, Any]:
    return latency_summary(times, warmup=warm, peak_vram_gib=r0.peak_gib())


def build_all(
    names: list[str], ckpt: Path, work: Path, calib: np.ndarray | None
) -> tuple[dict[str, Variant], dict[str, str]]:
    out: dict[str, Variant] = {}
    failed: dict[str, str] = {}
    for n in names:
        try:
            out[n] = build_variant(n, ckpt, work, calib)
            print(f"VARIANT {n} built in {out[n].info['build_seconds']} s", flush=True)
        except Exception as e:  # noqa: BLE001 - a failed variant is a reported result
            failed[n] = f"{type(e).__name__}: {e}"[:500]
            print(f"VARIANT_FAILED {n}: {failed[n]}", flush=True)
    return out, failed


def device_path_check(
    variants: dict[str, Variant],
    frames: list[tuple[Any, Any]],
    stress: dict[str, Any],
    dcfg: DepthBaselineConfig,
) -> dict[str, Any]:
    """Compare ``predict_device`` with the vendor ``predict`` on the warm-up frames (val_tune).

    A variant uses the device path only if every mask is identical and every score equal; any
    exception or mismatch keeps it on the vendor path, and the record says so.
    """
    report: dict[str, Any] = {}
    for n, v in variants.items():
        rec: dict[str, Any] = {"n_frame_conditions": 0, "n_masks": 0, "identical": True}
        try:
            for fr, entry in frames:
                depth_np = fr.depth()
                for c in conditions(fr, entry, stress, VAL_CONDS):
                    rgb_t, depth_t = upload(c, depth_np)
                    plane = plane_of(depth_t, fr.cam, dcfg)
                    xf = triton_prep(rgb_t, depth_t, fr.cam, plane, c.est).to(torch.float32)
                    xf = xf.div_(255.0)
                    ref_m, ref_s = v.predict(xf)
                    md, sd = v.predict_device(xf)
                    got_m = list(md.cpu().numpy().astype(bool))
                    got_s = [float(x) for x in sd.float().cpu().numpy()]
                    same = len(ref_m) == len(got_m) and all(
                        np.array_equal(a, b) for a, b in zip(ref_m, got_m, strict=True)
                    )
                    same = same and np.allclose(ref_s, got_s, rtol=0.0, atol=1e-6)
                    rec["n_frame_conditions"] += 1
                    rec["n_masks"] += len(ref_m)
                    rec["identical"] = bool(rec["identical"] and same)
        except Exception as e:  # noqa: BLE001 - a failed check keeps the vendor path
            rec["identical"] = False
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        v.device_path = bool(rec["identical"] and rec["n_frame_conditions"] > 0)
        rec["uses_device_path"] = v.device_path
        print(f"DEVICE_PATH {n} {rec}", flush=True)
        report[n] = rec
    return report


def evals_of(lines: list[dict[str, Any]], var: str, cond: str) -> list[FrameEval]:
    return [FrameEval.from_dict(ln["evals"][var][cond]) for ln in lines]


def read_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


PARITY_NOTE = (
    "raw outputs are per query and two-stage query selection can reorder queries under "
    "BF16/FP8/INT8, so their element-wise max error mixes reordering with rounding; "
    f"top_scores_max compares the sorted top-{TOP_K} query scores and is order-free; the "
    "binding check is the task metrics (spec R3 §3)"
)


def raw_outputs(
    v: Variant, frames: list[tuple[r0.Frame, dict[str, Any]]], dcfg: DepthBaselineConfig
) -> list[list[np.ndarray]]:
    """Raw network outputs on the first ``N_PARITY`` static frames (torch prep, vendor batch)."""
    if v.raw is None:
        return []
    outs = []
    for fr, _ in frames[:N_PARITY]:
        depth = torch.from_numpy(fr.depth()).to(r0.DEVICE)
        rgb = torch.from_numpy(np.ascontiguousarray(fr.rgb())).to(r0.DEVICE)
        x = fused_prep(rgb, depth, fr.cam, plane_of(depth, fr.cam, dcfg), None)
        outs.append(v.raw(student_batch(x)))
    return outs


def fingerprint(
    v: Variant, frame: tuple[r0.Frame, dict[str, Any]], dcfg: DepthBaselineConfig
) -> list[float]:
    """Top query scores on one fixed static frame: the variant's identity in this process."""
    raw = raw_outputs(v, [frame], dcfg)
    return [round(float(x), 7) for x in top_scores(raw[0][1], TOP_K)] if raw else []


# ----------------------------------------------------------------------------- isolation
# Several RF-DETR predictors built in one CUDA process interfere: on the L4 the outputs of
# the FP32 variants depended on which variants were built before them, deterministically,
# and one build order ended in "unspecified launch failure" (spec R3 decision log,
# benchmarks/colab/r3_order_check.py). Every variant therefore runs in its own process
# (``--stage worker``); the parent stages only merge the per-variant sweeps.

WORKER_DIR = "workers"
TEST_RECORD_REASONS = {
    1: None,
    2: "owner-approved second test_eval record (2026-12-07): record 1 compared against an "
    "FP32 reference damaged by building several variants in one CUDA process; record 2 runs "
    "every variant in its own process; selection re-applied on val_tune run 4 with the same "
    "rule and limits",
}


def _worker_files(out: Path, split: str, name: str) -> tuple[Path, Path]:
    d = out / WORKER_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{split}_{name}.jsonl", d / f"{split}_{name}.json"


def _torch_prep_variants(split: str) -> tuple[str, ...]:
    return ("bf16_eager", "fp32_vendor") if split == "val_tune" else ("bf16_eager",)


def stage_worker(args: argparse.Namespace) -> None:
    """One variant, one split, alone in this process: device-path check, fingerprint, raw
    parity (``val_tune``), warm-up and the resumable frame sweep."""
    lock, stress, lock_path = load_inputs(args)
    root, out, work = Path(args.root), Path(args.out), Path(args.work)
    ckpt, ck_sha = frozen_ckpt(args)
    dcfg = depth_cfg()
    if r0.on_cuda():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    n, split = args.variant, args.split
    conds = VAL_CONDS if split == "val_tune" else TEST_CONDS
    jl, js = _worker_files(out, split, n)
    rec = r0.base_record(lock_path, lock)
    rec.update({"stage": "worker", "split": split, "variant": n, "checkpoint_sha256": ck_sha})
    calib = None
    if n == "int8_qdq_onnx":
        calib = np.load(work / "calib.npy")  # written by the parent stage (train_distill)
    try:
        v = build_variant(n, ckpt, work, calib)
    except Exception as e:  # noqa: BLE001 - a failed variant is a reported result
        rec["failed"] = f"{type(e).__name__}: {e}"[:500]
        print(f"VARIANT_FAILED {n}: {rec['failed']}", flush=True)
        r0.write(out / WORKER_DIR, js.name, rec)
        return
    print(f"VARIANT {n} built in {v.info['build_seconds']} s", flush=True)
    warm = frames_for(lock, stress, root, "val_tune", 0)[:MIN_WARMUP]
    device_check = device_path_check({n: v}, warm[:N_DEVICE_CHECK], stress, dcfg)[n]
    fp_before = fingerprint(v, warm[0], dcfg)
    parity = None
    if split == "val_tune" and v.raw is not None:
        par_frames = frames_for(lock, stress, root, "val_tune", args.limit)
        raws = raw_outputs(v, par_frames, dcfg)
        ref_file = work / "parity_ref_fp32_eager.npz"
        if n == "fp32_eager":
            arrays: dict[str, Any] = {
                f"{i}_{j}": a for i, o in enumerate(raws) for j, a in enumerate(o)
            }
            np.savez(ref_file, **arrays)
        elif ref_file.exists():
            z = np.load(ref_file)
            ref = [[z[f"{i}_{j}"] for j in range(3)] for i in range(len(raws))]
            parity = parity_stats(ref, raws)
    extra = n in _torch_prep_variants(split)
    for fr, entry in warm:
        depth_np = fr.depth()
        for c in conditions(fr, entry, stress, conds[-1:]):
            rgb_t, depth_t = upload(c, depth_np)
            run_e2e(v, rgb_t, depth_t, fr.cam, c.est, dcfg, prep="triton")
            if extra:
                run_e2e(v, rgb_t, depth_t, fr.cam, c.est, dcfg, prep="torch")
    r0.reset_peak()
    frames = frames_for(lock, stress, root, split, args.limit)
    done = {ln["frame"] for ln in read_lines(jl)}
    t_start = time.perf_counter()
    with open(jl, "a", encoding="utf-8") as fh:
        for i, (fr, entry) in enumerate(frames):
            if fr.key in done:
                continue
            depth_np = fr.depth()
            line: dict[str, Any] = {"frame": fr.key, "scene": fr.scene, "evals": {n: {}}, "ms": {}}
            for c in conditions(fr, entry, stress, conds):
                rgb_t, depth_t = upload(c, depth_np)
                (m, s), st = run_e2e(v, rgb_t, depth_t, fr.cam, c.est, dcfg, prep="triton")
                line["evals"][n][c.key] = r0.eval_frame(fr, m, s, depth_np).to_dict()
                ms: dict[str, Any] = {n: st}
                if extra:
                    (m2, s2), st2 = run_e2e(v, rgb_t, depth_t, fr.cam, c.est, dcfg, prep="torch")
                    ms[f"{n}+torch_prep"] = st2
                    if args.score_torch_prep:  # R4 paired kernel check (spec R4 §4)
                        evs = line["evals"].setdefault(f"{n}+torch_prep", {})
                        evs[c.key] = r0.eval_frame(fr, m2, s2, depth_np).to_dict()
                line["ms"][c.key] = ms
            fh.write(json.dumps(line, allow_nan=True) + "\n")
            fh.flush()
            if i % 50 == 0:
                rate = (time.perf_counter() - t_start) / (i + 1)
                print(f"{split} {n} {i}/{len(frames)} {rate:.2f} s/frame", flush=True)
    peak = r0.peak_gib()
    fp_after = fingerprint(v, warm[0], dcfg)
    diff = max((abs(a - b) for a, b in zip(fp_before, fp_after, strict=True)), default=0.0)
    rec.update(
        {
            "info": v.info,
            "device_path_check": device_check,
            "device_path": v.device_path,
            "fingerprint": {
                "frame": warm[0][0].key,
                "top_scores": fp_before,
                "max_abs_change_after_sweep": diff,
            },
            "parity_vs_fp32_eager": parity,
            "n_lines": len(read_lines(jl)),
            "warmup_frames": len(warm),
            "peak_vram_gib": None if peak is None else round(peak, 4),
            "sweep_file": jl.name,
            "sweep_file_sha256": sha256_file(jl),
        }
    )
    r0.write(out / WORKER_DIR, js.name, rec)
    print(f"WORKER_DONE {split} {n} fingerprint_change={diff:.3g}", flush=True)


def run_workers(
    args: argparse.Namespace, split: str, names: list[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Run every variant in its own process (``fp32_eager`` first: it writes the raw-parity
    reference). A worker whose process dies is started once more; it resumes its sweep."""
    out = Path(args.out)
    order = sorted(names, key=lambda n: (n != "fp32_eager", VARIANTS.index(n)))
    infos: dict[str, dict[str, Any]] = {}
    lines: dict[str, list[dict[str, Any]]] = {}
    failed: dict[str, str] = {}
    for n in order:
        jl, js = _worker_files(out, split, n)
        rc = 0
        for attempt in (1, 2):
            if js.exists():
                break
            cmd = [sys.executable, "-u", __file__, "--stage", "worker", "--split", split]
            cmd += ["--variant", n, "--limit", str(args.limit), "--device", args.device]
            for k in ("root", "out", "work", "runs", "lock", "stress_lock"):
                cmd += [f"--{k.replace('_', '-')}", str(getattr(args, k))]
            rc = subprocess.call(cmd)
            print(f"WORKER {split} {n} attempt {attempt} exit {rc}", flush=True)
        if not js.exists():
            failed[n] = f"worker process ended without a result (exit {rc}, two attempts)"
            continue
        rec = json.loads(js.read_text())
        if rec.get("failed"):
            failed[n] = rec["failed"]
            continue
        infos[n], lines[n] = rec, read_lines(jl)
    return infos, lines, failed


def write_lines(path: Path, lines: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(json.dumps(ln, allow_nan=True) + "\n")


def kernel_sweep(
    frames: list[tuple[r0.Frame, dict[str, Any]]],
    warm: list[tuple[r0.Frame, dict[str, Any]]],
    stress: dict[str, Any],
    dcfg: DepthBaselineConfig,
    path: Path,
) -> list[dict[str, Any]]:
    """Model-free part of the val stage: kernel parity and the three pre-processing paths."""
    for fr, entry in warm:  # compile the kernel and warm every path, untimed
        depth_np = fr.depth()
        for c in conditions(fr, entry, stress, VAL_CONDS[-1:]):
            rgb_t, depth_t = upload(c, depth_np)
            plane = plane_of(depth_t, fr.cam, dcfg)
            fused_prep(rgb_t, depth_t, fr.cam, plane, c.est)
            triton_prep(rgb_t, depth_t, fr.cam, plane, c.est)
            r2_prep(c.rgb, depth_np, fr.cam, c.est, c.true, dcfg)
    done = {ln["frame"] for ln in read_lines(path)}
    with open(path, "a", encoding="utf-8") as fh:
        for fr, entry in frames:
            if fr.key in done:
                continue
            depth_np = fr.depth()
            line: dict[str, Any] = {"frame": fr.key, "scene": fr.scene, "kernel": {}, "ms": {}}
            for c in conditions(fr, entry, stress, VAL_CONDS):
                t_up = _now()
                rgb_t, depth_t = upload(c, depth_np)
                t_up = (_now() - t_up) * 1e3
                plane = plane_of(depth_t, fr.cam, dcfg)
                t0 = _now()
                ref = fused_prep(rgb_t, depth_t, fr.cam, plane, c.est)
                t1 = _now()
                tri = triton_prep(rgb_t, depth_t, fr.cam, plane, c.est)
                t2 = _now()
                r2x = r2_prep(c.rgb, depth_np, fr.cam, c.est, c.true, dcfg)
                t3 = _now()
                d_ref = (tri.to(torch.int16) - ref.to(torch.int16)).abs()
                r2t = torch.from_numpy(r2x).permute(2, 0, 1).to(r0.DEVICE).to(torch.int16)
                d_r2 = (tri.to(torch.int16) - r2t).abs()
                line["kernel"][c.key] = {
                    "parity": kernel_parity(
                        tri,
                        triton_prep(rgb_t, depth_t, fr.cam, plane, c.est, levels=True),
                        fused_prep_levels(rgb_t, depth_t, fr.cam, plane, c.est),
                        VENDOR_MEANS,
                        VENDOR_STDS,
                    ),
                    "max_level_diff_vs_ref": float(d_ref.max()),
                    "frac_diff_vs_ref": float((d_ref > 0).float().mean()),
                    "max_level_diff_vs_r2": float(d_r2.max()),
                    "frac_diff_vs_r2": float((d_r2 > 0).float().mean()),
                    "norm_max_abs_vs_ref": float(
                        (student_batch(tri) - student_batch(ref)).abs().max()
                    ),
                }
                line["ms"][c.key] = {
                    "prep_torch": (t1 - t0) * 1e3,
                    "prep_triton": (t2 - t1) * 1e3,
                    "prep_r2_path": (t3 - t2) * 1e3,
                    "upload": t_up,
                }
            fh.write(json.dumps(line, allow_nan=True) + "\n")
            fh.flush()
    return read_lines(path)


# ----------------------------------------------------------------------------- val stage


def stage_val(args: argparse.Namespace) -> None:
    lock, stress, lock_path = load_inputs(args)
    root, out, work = Path(args.root), Path(args.out), Path(args.work)
    ckpt, ck_sha = frozen_ckpt(args)
    dcfg = depth_cfg()
    if r0.on_cuda():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    names = [n for n in args.variants.split(",") if n]
    work.mkdir(parents=True, exist_ok=True)
    calib = None
    calib_meta: dict[str, Any] | None = None
    if "int8_qdq_onnx" in names:
        t0 = time.perf_counter()
        cached = work / "calib.npy"
        calib = np.load(cached) if cached.exists() else calibration_batch(lock, root, dcfg)
        calib_meta = {
            "n": int(calib.shape[0]),
            "tag": CALIB_TAG,
            "split": "train_distill",
            "rule": "SHA-256 order of 'r3-calib-v1|frame'; even ranks clean, odd ranks the R2 "
            "motion recipe (draw_sample, motion=True)",
            "sha256_of_array": hashlib.sha256(calib.tobytes()).hexdigest(),
            "seconds": round(time.perf_counter() - t0, 1),
            "reused_saved_array": cached.exists(),
        }
        if not cached.exists():
            np.save(cached, calib)
    frames = frames_for(lock, stress, root, "val_tune", args.limit)
    warm = frames[: min(MIN_WARMUP, len(frames))]
    klines = kernel_sweep(frames, warm, stress, dcfg, out / "r3_val_kernel.jsonl")
    infos, per_variant, failed = run_workers(args, "val_tune", names)
    lines = merge_lines(klines, per_variant)
    sweep = out / "r3_val.jsonl"
    write_lines(sweep, lines)
    want = sorted(fr.key for fr, _ in frames)
    for n, vl in per_variant.items():
        if sorted(ln["frame"] for ln in vl) != want:
            raise SystemExit(f"val sweep of {n} does not cover exactly the val_tune frames")
    if sorted(ln["frame"] for ln in lines) != want:
        raise SystemExit("val sweep does not cover exactly the val_tune frames")
    peaks = [i["peak_vram_gib"] for i in infos.values() if i.get("peak_vram_gib") is not None]
    peak = max(peaks) if peaks else None

    # Accuracy per variant against both references, per condition.
    conds = [f"{c}/{m}" for c, m in VAL_CONDS]
    kstats = [k for ln in lines for k in ln["kernel"].values()]
    kernel = {
        key: [k[key] for k in kstats]
        for key in (
            "max_level_diff_vs_ref",
            "frac_diff_vs_ref",
            "max_level_diff_vs_r2",
            "frac_diff_vs_r2",
            "norm_max_abs_vs_ref",
        )
    }
    kp_runs = [k["parity"] for k in kstats]
    accuracy: dict[str, Any] = {}
    for n in infos:
        accuracy[n] = {}
        for ref_name in REFERENCES:
            if ref_name not in infos:
                continue
            accuracy[n][ref_name] = {
                c: accuracy_check(evals_of(lines, n, c), evals_of(lines, ref_name, c))
                for c in conds
            }

    # Timing summaries over every timed frame x condition.
    def times(var: str, stage: str) -> list[float]:
        return [ln["ms"][c][var][stage] for ln in lines for c in conds if var in ln["ms"][c]]

    timing = {
        n: {
            st: latency(times(n, st), len(warm))
            for st in ("plane", "prep", "predict", "centroids", "e2e")
        }
        for n in list(infos)
        + [f"{x}+torch_prep" for x in ("bf16_eager", "fp32_vendor") if x in infos]
    }
    prep_timing = {
        p: latency([ln["ms"][c][p] for ln in lines for c in conds], len(warm))
        for p in ("upload", "prep_torch", "prep_triton", "prep_r2_path")
    }
    candidates: dict[str, dict[str, Any]] = {}
    for n in infos:
        if n in NOT_SELECTABLE or infos[n]["info"].get("timing_valid") is False:
            continue
        checks = {
            ref: {"passes": all(accuracy[n][ref][c]["passes"] for c in conds)}
            for ref in accuracy[n]
        }
        try:
            ok = passes_all(checks)
        except ValueError:
            ok = False
        candidates[n] = {"p99_ms": timing[n]["e2e"]["p99_ms"], "passes": ok}
    selection = select_variant(candidates)
    rec = r0.base_record(lock_path, lock)
    rec.update(
        {
            "stage": "val",
            "split": "val_tune",
            "pipeline": PIPELINE,
            "device_path_check": {n: i["device_path_check"] for n, i in infos.items()},
            "isolation": ISOLATION,
            "fingerprints": {n: i["fingerprint"] for n, i in infos.items()},
            "stress_lock_content_sha256": stress["content_sha256"],
            "checkpoint": {"arm": ARM, "sha256": ck_sha, "threshold": THRESHOLD},
            "conditions": conds,
            "n_frames": len(lines),
            "warmup_frames": len(warm),
            "variants": {n: i["info"] for n, i in infos.items()},
            "variants_failed": failed,
            "calibration": calib_meta,
            "numeric_parity_vs_fp32_eager": {
                n: i["parity_vs_fp32_eager"]
                for n, i in infos.items()
                if i.get("parity_vs_fp32_eager")
            }
            | {"note": PARITY_NOTE},
            "accuracy": accuracy,
            "timing": timing,
            "candidates": candidates,
            "not_selectable": NOT_SELECTABLE,
            "selection": selection,
            "peak_vram_gib": peak,
            "peak_vram_gib_per_variant": {n: i["peak_vram_gib"] for n, i in infos.items()},
            "sweep_file": sweep.name,
            "sweep_file_sha256": sha256_file(sweep),
            "debug_limit": args.limit,
        }
    )
    r0.write(out, "variants_val.json", rec)
    kp = r0.base_record(lock_path, lock)
    kp.update(
        {
            "stage": "kernel",
            "split": "val_tune",
            "row_iters": DEFAULT_ROW_ITERS,
            "block": BLOCK,
            "n_frame_conditions": len(kernel["frac_diff_vs_ref"]),
            "vs_torch_reference": {
                "max_level_diff": max(kernel["max_level_diff_vs_ref"], default=None),
                "max_frac_pixels_differing": max(kernel["frac_diff_vs_ref"], default=None),
                "mean_frac_pixels_differing": float(np.mean(kernel["frac_diff_vs_ref"])),
                "norm_input_max_abs_after_resize": max(kernel["norm_max_abs_vs_ref"], default=None),
                "float_parity": {
                    "rule": "kernel floats before rounding within 1e-3 of the reference on the "
                    "normalised input, uint8 = the kernel's own floats rounded half to even, "
                    "uint8 differences <= 1 level (spec R3 §2)",
                    "normalised_max_abs": max(
                        (max(k["normalised_max_abs_per_channel"]) for k in kp_runs), default=None
                    ),
                    "levels_max_abs": max((k["levels_max_abs"] for k in kp_runs), default=None),
                    "kernel_rounding_consistent": all(
                        k["kernel_rounding_consistent"] for k in kp_runs
                    ),
                    "u8_max_frac_differing": max(
                        (max(k["u8_frac_differing_per_channel"]) for k in kp_runs), default=None
                    ),
                    "passes": bool(kp_runs) and all(k["passes"] for k in kp_runs),
                },
            },
            "vs_r2_path": {
                "max_level_diff": max(kernel["max_level_diff_vs_r2"], default=None),
                "max_frac_pixels_differing": max(kernel["frac_diff_vs_r2"], default=None),
                "mean_frac_pixels_differing": float(np.mean(kernel["frac_diff_vs_r2"])),
            },
            "prep_timing": prep_timing,
            "task_metrics": "triton prep feeds every variant in variants_val.json; fp32_vendor "
            "there is directly comparable with the R2 freeze",
            "debug_limit": args.limit,
        }
    )
    r0.write(out, "kernel_parity.json", kp)
    if not args.limit and selection["selected"] is not None:
        sel = {
            "checkpoint_sha256": ck_sha,
            "selected": selection["selected"],
            "variants": sorted(infos),
            "onnx": {
                n: i["info"]["onnx_file_sha256"]
                for n, i in infos.items()
                if i["info"].get("onnx_file_sha256")
            },
            "device_path": {n: i["device_path"] for n, i in infos.items()},
            "fingerprints": {n: i["fingerprint"]["top_scores"] for n, i in infos.items()},
        }
        r0.write(out, "selection_marker.json", sel)
    print(f"SELECTED {selection['selected']}", flush=True)


# ----------------------------------------------------------------------------- test stage


def stage_test(args: argparse.Namespace) -> None:
    lock, stress, lock_path = load_inputs(args)
    root, out, work = Path(args.root), Path(args.out), Path(args.work)
    ckpt, ck_sha = frozen_ckpt(args)
    dcfg = depth_cfg()
    if r0.on_cuda():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    marker = json.loads((out / "selection_marker.json").read_text())
    if marker["checkpoint_sha256"] != ck_sha:
        raise SystemExit("checkpoint differs from the selection marker")
    guard: dict[str, str] = {ARM: ck_sha, "selected": marker["selected"]}
    guard_file = "test_eval_marker.json"
    if args.record > 1:
        # Owner-approved further record (spec R3 decision log, 2026-12-07); its own guard.
        guard |= {"record": str(args.record), "reason": str(TEST_RECORD_REASONS[args.record])}
        guard_file = f"test_eval_marker_record{args.record}.json"
    if not args.limit:
        one_time_guard(out / guard_file, guard)
    if "int8_qdq_onnx" in marker["variants"] and not (work / "calib.npy").exists():
        work.mkdir(parents=True, exist_ok=True)
        np.save(work / "calib.npy", calibration_batch(lock, root, dcfg))
    infos, per_variant, failed = run_workers(args, "test_eval", list(marker["variants"]))
    for n, sha in marker.get("onnx", {}).items():
        if n in infos and infos[n]["info"].get("onnx_file_sha256") != sha:
            print(f"NOTE {n}: ONNX file differs from the val build (export is not byte-stable)")
    for n, i in infos.items():
        if marker.get("device_path", {}).get(n, i["device_path"]) != i["device_path"]:
            print(f"NOTE {n}: device path {i['device_path']} differs from the val run", flush=True)
        want_fp = marker.get("fingerprints", {}).get(n)
        if want_fp is not None and want_fp != i["fingerprint"]["top_scores"]:
            print(f"NOTE {n}: fingerprint differs from the val run", flush=True)
    frames = frames_for(lock, stress, root, "test_eval", args.limit)
    lines = merge_lines([], per_variant)
    sweep = out / "r3_test.jsonl"
    write_lines(sweep, lines)
    want = sorted(fr.key for fr, _ in frames)
    for n, vl in per_variant.items():
        if sorted(ln["frame"] for ln in vl) != want:
            raise SystemExit(f"test sweep of {n} does not cover exactly the test_eval frames")
    warm = frames_for(lock, stress, root, "val_tune", 0)[:MIN_WARMUP]
    peaks = [i["peak_vram_gib"] for i in infos.values() if i.get("peak_vram_gib") is not None]
    peak = max(peaks) if peaks else None
    conds = [f"{c}/{m}" for c, m in TEST_CONDS]
    accuracy = {
        n: {
            c: accuracy_check(evals_of(lines, n, c), evals_of(lines, "fp32_vendor", c))
            for c in conds
        }
        for n in infos
    }

    def times(var: str) -> list[float]:
        return [ln["ms"][c][var]["e2e"] for ln in lines for c in conds if var in ln["ms"][c]]

    timing = {
        n: latency(times(n), len(warm))
        for n in list(infos) + (["bf16_eager+torch_prep"] if "bf16_eager" in infos else [])
    }
    sel = marker["selected"]
    h4 = None
    if sel in infos and "bf16_eager+torch_prep" in timing:
        h4 = h4_verdict(
            timing[sel]["p99_ms"],
            timing["bf16_eager+torch_prep"]["p99_ms"],
            {c: accuracy[sel][c] for c in H4_CONDS},
        )
    rec = r0.base_record(lock_path, lock)
    rec.update(
        {
            "stage": "test",
            "record": args.record,
            "record_reason": TEST_RECORD_REASONS.get(args.record),
            "pipeline": PIPELINE,
            "device_path_check": {n: i["device_path_check"] for n, i in infos.items()},
            "isolation": ISOLATION,
            "fingerprints": {n: i["fingerprint"] for n, i in infos.items()},
            "stress_lock_content_sha256": stress["content_sha256"],
            "checkpoint": {"arm": ARM, "sha256": ck_sha, "threshold": THRESHOLD},
            "selected": sel,
            "conditions": conds,
            "n_frames": len(lines),
            "warmup_frames": len(warm),
            "variants": {n: i["info"] for n, i in infos.items()},
            "variants_failed": failed,
            "accuracy_vs_fp32_vendor": accuracy,
            "timing_e2e": timing,
            "h4": h4,
            "peak_vram_gib": peak,
            "peak_vram_gib_per_variant": {n: i["peak_vram_gib"] for n, i in infos.items()},
            "sweep_file": sweep.name,
            "sweep_file_sha256": sha256_file(sweep),
            "debug_limit": args.limit,
        }
    )
    r0.write(out, "variants_test.json", rec)
    print(f"H4 {None if h4 is None else h4['verdict']}", flush=True)


# ----------------------------------------------------------------------------- roofline


def stage_roofline(args: argparse.Namespace) -> None:
    """Timing only on ``val_tune`` (``v250_t33.3`` per-row): prep paths and network variants."""
    lock, stress, lock_path = load_inputs(args)
    root, out, work = Path(args.root), Path(args.out), Path(args.work)
    ckpt, ck_sha = frozen_ckpt(args)
    dcfg = depth_cfg()
    names = [n for n in args.variants.split(",") if n]
    variants, failed = build_all(names, ckpt, work, None)
    frames = frames_for(lock, stress, root, "val_tune", args.limit)
    # A debug limit keeps one warm-up frame so that the dry run times something.
    n_warm = 1 if args.limit else min(MIN_WARMUP, len(frames))
    rec_t: dict[str, list[float]] = {}
    for i, (fr, entry) in enumerate(frames):
        depth_np = fr.depth()
        (c,) = conditions(fr, entry, stress, VAL_CONDS[-1:])
        rgb_t, depth_t = upload(c, depth_np)
        plane = plane_of(depth_t, fr.cam, dcfg)
        t0 = _now()
        ref = fused_prep(rgb_t, depth_t, fr.cam, plane, c.est)
        t1 = _now()
        triton_prep(rgb_t, depth_t, fr.cam, plane, c.est)
        t2 = _now()
        batch = student_batch(ref)
        if i >= n_warm:
            rec_t.setdefault("prep_torch", []).append((t1 - t0) * 1e3)
            rec_t.setdefault("prep_triton", []).append((t2 - t1) * 1e3)
        for n, v in variants.items():
            if v.raw is None:
                continue
            nat = getattr(v.predictor, "_native_model", None)
            if nat is None:
                continue
            ta = _now()
            with torch.inference_mode():
                nat._run_inference_batch(batch)
            tb = _now()
            if i >= n_warm:
                rec_t.setdefault(f"network_{n}", []).append((tb - ta) * 1e3)
    h, w = frames[0][0].cam.height, frames[0][0].cam.width
    bytes_px = 4 + 3 + 4  # read depth (f32) + RGB (u8 x3, cached taps), write 4 x u8
    timing = {k: latency_summary(v, warmup=n_warm) for k, v in rec_t.items()}
    p50_raw = timing["prep_triton"]["p50_ms"]
    p50 = float(p50_raw) / 1e3 if p50_raw else 0.0
    rec = r0.base_record(lock_path, lock)
    rec.update(
        {
            "stage": "roofline",
            "split": "val_tune",
            "condition": "v250_t33.3/per_row",
            "checkpoint_sha256": ck_sha,
            "variants": {n: v.info for n, v in variants.items()},
            "variants_failed": failed,
            "timing": timing,
            "kernel_bandwidth": {
                "bytes_per_pixel_min": bytes_px,
                "frame_px": h * w,
                "achieved_gb_s_at_p50": h * w * bytes_px / p50 / 1e9 if p50 else None,
            },
            "n_frames": len(frames),
            "warmup_frames": n_warm,
            "debug_limit": args.limit,
        }
    )
    platform = rec["provenance"].get("platform", "unknown")
    part = f"_part_{args.part}" if args.part else ""
    r0.write(out, f"roofline_{platform}{part}.json", rec)


ROOF_ISOLATION = (
    "one CUDA process per part (--stage roofline --part): the prep part times both prep "
    "paths with no model loaded; each network part loads one variant (spec R3 decision log)"
)


def stage_roofline_merge(args: argparse.Namespace) -> None:
    """Merge per-process roofline parts into ``roofline_<platform>.json``."""
    out = Path(args.out)
    parts = sorted(out.glob("roofline_*_part_*.json"))
    if not parts:
        raise SystemExit("no roofline parts to merge")
    recs = {p: json.loads(p.read_text()) for p in parts}
    platforms = {r["provenance"].get("platform", "unknown") for r in recs.values()}
    if len(platforms) != 1:
        raise SystemExit(f"roofline parts come from several platforms: {platforms}")
    prep = [r for p, r in recs.items() if p.stem.endswith("_part_prep")]
    if len(prep) != 1:
        raise SystemExit("exactly one prep part is required")
    merged = dict(prep[0])
    timing = {k: v for k, v in prep[0]["timing"].items() if k.startswith("prep_")}
    variants: dict[str, Any] = {}
    failed: dict[str, str] = {}
    for r in recs.values():
        timing |= {k: v for k, v in r["timing"].items() if k.startswith("network_")}
        variants |= r["variants"]
        failed |= r["variants_failed"]
    merged.update(
        {
            "timing": timing,
            "variants": variants,
            "variants_failed": failed,
            "isolation": ROOF_ISOLATION,
            "parts": [{"file": p.name, "sha256": sha256_file(p)} for p in parts],
        }
    )
    r0.write(out, f"roofline_{platforms.pop()}.json", merged)


# ----------------------------------------------------------------------------- vlm


def stage_vlm(args: argparse.Namespace) -> None:
    from rgbd_lab.edge import vlm as V

    lock, stress, lock_path = load_inputs(args)
    root, out = Path(args.root), Path(args.out)
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    repo, rev = "Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"
    want = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
    from huggingface_hub import hf_hub_download

    wfile = Path(hf_hub_download(repo, "model.safetensors", revision=rev))
    if sha256_file(wfile) != want:
        raise SystemExit("VLM weights differ from the pinned SHA-256")
    proc = AutoProcessor.from_pretrained(repo, revision=rev)
    proc.tokenizer.padding_side = "left"
    model = (
        AutoModelForImageTextToText.from_pretrained(repo, revision=rev, dtype=torch.bfloat16)
        .to(r0.DEVICE)
        .eval()
    )
    frames = frames_for(lock, stress, root, args.vlm_split, args.limit)
    by_key = {fr.key: (fr, e) for fr, e in frames}
    cands = []
    for fr, _ in frames:
        masks, regimes, _, _, _ = fr.gt()
        for g, (m, reg) in enumerate(zip(masks, regimes, strict=True)):
            cands.append(
                {
                    "scene": fr.scene,
                    "frame": fr.key,
                    "gt_index": g,
                    "regime": reg,
                    "area_px": int(m.sum()),
                }
            )
    picks = V.select_instances(cands, n=args.vlm_n or V.N_INSTANCES)
    path = out / "vlm_answers.jsonl"
    done = {(r["frame"], r["gt_index"]) for r in read_lines(path)}
    blur = float(stress["config"]["blur_max_step_px"])
    cache: dict[str, dict[str, np.ndarray]] = {}

    def images(fr: r0.Frame, entry: dict[str, Any]) -> dict[str, np.ndarray]:
        if fr.key not in cache:
            cache.clear()
            rgb, depth = fr.rgb(), fr.depth()
            true = motion_params(stress, entry, V.CELL, estimated=False)
            est = motion_params(stress, entry, V.CELL, estimated=True)
            mov = moving_rgb(rgb, depth, fr.cam, true, blur_max_step_px=blur, device=r0.DEVICE)
            cor = fuse_rgb(
                mov,
                depth,
                fr.cam,
                mode="per_row",
                estimated=est,
                true_params=true,
                device=r0.DEVICE,
            )
            cache[fr.key] = {"static": rgb, "uncorrected": mov, "corrected": cor}
        return cache[fr.key]

    def crop(img: np.ndarray, box: tuple[int, int, int, int]) -> Image.Image:
        x0, y0, x1, y1 = box
        im = Image.fromarray(img[y0:y1, x0:x1])
        s = V.CROP_LONG_SIDE / max(im.size)
        return im.resize(
            (max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.Resampling.BICUBIC
        )

    picks.sort(key=lambda p: (p["frame"], p["gt_index"]))
    t0 = time.perf_counter()
    with open(path, "a", encoding="utf-8") as fh:
        for i, p in enumerate(picks):
            if (p["frame"], p["gt_index"]) in done:
                continue
            fr, entry = by_key[p["frame"]]
            masks, _, _, _, _ = fr.gt()
            box = V.crop_box(masks[p["gt_index"]])
            ims = images(fr, entry)
            msgs, keys = [], []
            for cond in V.CONDITIONS:
                pil = crop(ims[cond], box)
                for q, text in V.QUESTIONS.items():
                    msgs.append(
                        [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": pil},
                                    {"type": "text", "text": text},
                                ],
                            }
                        ]
                    )
                    keys.append((cond, q))
            enc = proc.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
            ).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=V.MAX_NEW_TOKENS, do_sample=False)
            texts = proc.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
            ans: dict[str, dict[str, str]] = {c: {} for c in V.CONDITIONS}
            for (cond, q), t in zip(keys, texts, strict=True):
                ans[cond][q] = t.strip()
            rec = {**p, "box": list(box), "gt_count": V.count_in_box(masks, box), "answers": ans}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(
                    f"vlm {i}/{len(picks)} {(time.perf_counter() - t0) / (i + 1):.2f} s/inst",
                    flush=True,
                )
    recs = read_lines(path)
    result = r0.base_record(lock_path, lock)
    result.update(
        {
            "stage": "vlm",
            "stress_lock_content_sha256": stress["content_sha256"],
            "model": {
                "repo": repo,
                "revision": rev,
                "weights_sha256": want,
                "dtype": "bfloat16",
                "decoding": "greedy",
                "max_new_tokens": V.MAX_NEW_TOKENS,
            },
            "split": args.vlm_split,
            "cell": V.CELL,
            "sampling": {
                "tag": V.SAMPLE_TAG,
                "n_target": V.N_INSTANCES,
                "min_area_px": V.MIN_AREA_PX,
                "pad_frac": V.PAD_FRAC,
                "crop_long_side": V.CROP_LONG_SIDE,
            },
            "scores": V.score(recs),
            "answers_file": path.name,
            "answers_file_sha256": sha256_file(path),
            "debug_limit": args.limit,
        }
    )
    r0.write(out, "vlm_crops.json", result)


# ----------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        required=True,
        choices=["val", "test", "vlm", "roofline", "roofline_merge", "worker"],
    )
    ap.add_argument("--variant", default="", help="worker stage: the one variant to run")
    ap.add_argument("--split", default="val_tune", choices=["val_tune", "test_eval"])
    ap.add_argument("--part", default="", help="roofline stage: write a per-process part file")
    ap.add_argument(
        "--record", type=int, default=1, choices=[1, 2], help="test stage: which test_eval record"
    )
    ap.add_argument("--root", default="/content/data/tless")
    ap.add_argument("--out", default="/content/out/r3")
    ap.add_argument("--work", default="/content/r3_work")
    ap.add_argument("--runs", default="/content/r2_runs")
    ap.add_argument("--lock", default=str(REPO / "benchmarks/frozen/rgbd-eval-v1.lock.json"))
    ap.add_argument(
        "--stress-lock", default=str(REPO / "benchmarks/frozen/motion-stress-v1.lock.json")
    )
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--limit", type=int, default=0, help="debug only: first N frames")
    ap.add_argument(
        "--score-torch-prep",
        action="store_true",
        help="worker stage: also score the PyTorch-prep outputs (R4 paired kernel check)",
    )
    ap.add_argument("--vlm-n", type=int, default=0, help="debug only: fewer VLM instances")
    ap.add_argument(
        "--vlm-split",
        default="test_eval",
        choices=["test_eval", "val_tune"],
        help="val_tune only for dry runs of the fixed VLM protocol",
    )
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    r0.DEVICE = args.device
    Path(args.out).mkdir(parents=True, exist_ok=True)
    stages = {
        "val": stage_val,
        "test": stage_test,
        "vlm": stage_vlm,
        "roofline": stage_roofline,
        "roofline_merge": stage_roofline_merge,
        "worker": stage_worker,
    }
    stages[args.stage](args)


if __name__ == "__main__":
    main()
