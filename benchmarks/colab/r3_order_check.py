"""Gate R3 diagnostic: does the order in which variants are built change the FP32 outputs?

The one-time ``test_eval`` record built the variants in the selection marker's (alphabetical)
order, BF16 first, while the ``val_tune`` stage built them in ``VARIANTS`` order, FP32 first.
In the test record both FP32 variants scored well below every other variant and below the R2
record of the same checkpoint. This script repeats the build and the per-frame run in several
orders, each in a fresh process (fresh CUDA context), on ``val_tune`` frames only, and records
F1@0.5 per variant plus the raw top query scores of a fixed input. No ``test_eval`` data is
read.

Usage (on the VM, from the repo root):
    python3 benchmarks/colab/r3_order_check.py --out /content/out/r3_order   # all modes
    python3 benchmarks/colab/r3_order_check.py --mode test_order ...          # one mode
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r0_baselines as r0  # noqa: E402
import r3_edge as e  # noqa: E402

from rgbd_lab.edge.prep import student_batch  # noqa: E402
from rgbd_lab.edge.selection import _f1  # noqa: E402
from rgbd_lab.eval.metrics import FrameEval  # noqa: E402

FP32 = ("fp32_eager", "fp32_vendor")
BF16 = ("bf16_compile", "bf16_eager", "bf16_inductor")
# mode -> (build order, variants run per frame, in that order)
MODES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "fp32_only": (FP32, FP32),
    "val_order": (("fp32_vendor", "fp32_eager", "bf16_eager", "bf16_compile", "bf16_inductor"),)
    * 2,
    "test_order": (BF16 + FP32,) * 2,
    "test_build_fp32_run": (BF16 + FP32, FP32),
    "after_bf16_compile": (("bf16_compile",) + FP32,) * 2,
    "after_bf16_eager": (("bf16_eager",) + FP32,) * 2,
    "after_bf16_inductor": (("bf16_inductor",) + FP32,) * 2,
}
CONDS = (("v000", "static"), ("v250_t33.3", "per_row"))
N_FRAMES = 48
TOP = 20


def run_mode(mode: str, args: argparse.Namespace) -> dict[str, Any]:
    build, run = MODES[mode]
    lock, stress, lock_path = e.load_inputs(args)
    ckpt, ck_sha = e.frozen_ckpt(args)
    dcfg = e.depth_cfg()
    torch.backends.cuda.matmul.allow_tf32 = True  # as stage_val and stage_test
    torch.backends.cudnn.allow_tf32 = True
    variants, failed = e.build_all(list(build), ckpt, Path(args.work), None)
    frames = e.frames_for(lock, stress, Path(args.root), "val_tune", args.n_frames)
    device = e.device_path_check(variants, frames[: e.N_DEVICE_CHECK // 2], stress, dcfg)
    # Fixed input: the first frame, static, Triton prep (as run_e2e).
    fr0, _ = frames[0]
    rgb_t, depth_t = e.upload(e.Cond("v000/static", fr0.rgb(), None, None), fr0.depth())
    plane = e.plane_of(depth_t, fr0.cam, dcfg)
    x0 = student_batch(e.triton_prep(rgb_t, depth_t, fr0.cam, plane, None))  # network input
    evals: dict[str, dict[str, list[FrameEval]]] = {n: {} for n in run}
    tops_before = {n: e._torch_raw(variants[n].predictor)(x0)[1] for n in FP32 if n in variants}
    for fr, entry in frames:
        depth_np = fr.depth()
        for c in e.conditions(fr, entry, stress, CONDS):
            rgb_t, depth_t = e.upload(c, depth_np)
            for n in run:
                if n not in variants:
                    continue
                (m, s), _ = e.run_e2e(
                    variants[n], rgb_t, depth_t, fr.cam, c.est, dcfg, prep="triton"
                )
                evals[n].setdefault(c.key, []).append(r0.eval_frame(fr, m, s, depth_np))
    tops_after = {n: e._torch_raw(variants[n].predictor)(x0)[1] for n in FP32 if n in variants}

    def top(a: np.ndarray) -> list[float]:
        s = 1.0 / (1.0 + np.exp(-a.max(-1).reshape(-1).astype(np.float64)))
        return [round(float(t), 6) for t in np.sort(s)[::-1][:TOP]]

    rec = r0.base_record(lock_path, lock)
    rec.update(
        {
            "mode": mode,
            "build_order": list(build),
            "run_order": list(run),
            "failed": failed,
            "device_path": {n: d["uses_device_path"] for n, d in device.items()},
            "n_frames": len(frames),
            "f1": {n: {k: _f1(v) for k, v in per.items()} for n, per in evals.items()},
            "n_pred": {
                n: {k: int(sum(len(f.scores) for f in v)) for k, v in per.items()}
                for n, per in evals.items()
            },
            "fp32_top_scores_before_sweep": {n: top(a) for n, a in tops_before.items()},
            "fp32_top_scores_after_sweep": {n: top(a) for n, a in tops_after.items()},
            "checkpoint_sha256": ck_sha,
            "split": "val_tune",
        }
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="", choices=["", *MODES])
    ap.add_argument("--root", default="/content/data/tless")
    ap.add_argument("--out", default="/content/out/r3_order")
    ap.add_argument("--work", default="/content/r3_work")
    ap.add_argument("--runs", default="/content/r2_runs")
    ap.add_argument("--lock", default=str(e.REPO / "benchmarks/frozen/rgbd-eval-v1.lock.json"))
    ap.add_argument(
        "--stress-lock", default=str(e.REPO / "benchmarks/frozen/motion-stress-v1.lock.json")
    )
    ap.add_argument("--n-frames", type=int, default=N_FRAMES)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: dry run only")
    args = ap.parse_args()
    r0.DEVICE = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode:
        t0 = time.perf_counter()
        rec = run_mode(args.mode, args)
        rec["seconds"] = round(time.perf_counter() - t0, 1)
        (out / f"order_{args.mode}.json").write_text(json.dumps(rec, indent=1, allow_nan=True))
        print(
            f"ORDER {args.mode} f1={rec['f1']} top1_fp32="
            f"{ {n: t[:1] for n, t in rec['fp32_top_scores_after_sweep'].items()} }",
            flush=True,
        )
        return
    for mode in MODES:  # one fresh process per mode
        cmd = [sys.executable, "-u", __file__, "--mode", mode]
        for k in ("root", "out", "work", "runs", "lock", "stress_lock", "n_frames", "device"):
            cmd += [f"--{k.replace('_', '-')}", str(getattr(args, k))]
        rc = subprocess.call(cmd)
        print(f"ORDER_MODE_DONE {mode} rc={rc}", flush=True)


if __name__ == "__main__":
    main()
