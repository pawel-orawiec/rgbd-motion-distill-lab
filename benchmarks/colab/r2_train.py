"""Gate R2 Phase 2: train the RF-DETR-Seg Nano students with the vendor trainer (spec R2 §5).

Stages:

* ``prepare`` - check the pinned Nano checkpoint's SHA-256 and write the zero-initialised
  4-channel copy (RGB filters unchanged, height filter zero) used as ``pretrain_weights``.
* ``train --arm <arm>`` - one arm on ``<data>/<arm>`` with the shared settings in ``TRAIN``.
  Validation is the shared GT-labelled ``val_tune`` set; the vendor keeps the best checkpoint
  by mask mAP@50:95 on it (``checkpoint_best_total.pth``). ``run_test`` stays off.
* ``summarise --arm <arm>`` - CPU: ``train_<arm>.json`` with the curves from the vendor's
  ``metrics.csv``, the selected epoch and the checkpoint's SHA-256.

Every arm uses exactly the same ``TRAIN`` values; they are fixed here before the first run.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rgbd_lab.data.bop import sha256_file  # noqa: E402
from rgbd_lab.distill.dataset import ARMS  # noqa: E402
from rgbd_lab.distill.stem import stem_key, widen_stem_zero  # noqa: E402
from rgbd_lab.platform import collect_provenance  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
NANO_SHA256 = "a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b"
NANO_URL = "https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth"
WIDENED = "rf-detr-seg-nano_rgbh_zero.pth"

# Shared training settings (spec R2 §5). Vendor defaults are kept unless listed here.
TRAIN: dict[str, Any] = {
    "epochs": 12,
    "batch_size": 16,
    "grad_accum_steps": 1,
    "lr": 1e-4,
    "lr_encoder": 1.5e-4,
    "weight_decay": 1e-4,
    "seed": 0,
    "num_workers": 8,
    "use_ema": True,
    "best_model_metric": "map",  # segmentation: val mask mAP@50:95
    "compute_val_loss": True,  # validation-loss curve in metrics.csv
    "early_stopping": False,
    "run_test": False,
    "eval_interval": 1,
    "checkpoint_interval": 100,  # only best/last are kept
    "tensorboard": False,
    "wandb": False,
    "mlflow": False,
    "progress_bar": None,
    "class_names": ["part"],
}
NUM_CHANNELS = 4
RESOLUTION = 312  # Nano default; the R1 latency screen used it


def stage_prepare(args: argparse.Namespace) -> None:
    src = Path(args.ckpt)
    digest = sha256_file(src)
    if digest != NANO_SHA256:
        raise RuntimeError(f"Nano checkpoint SHA-256 mismatch: {digest}")
    raw = torch.load(src, map_location="cpu", weights_only=False)
    wide = widen_stem_zero(raw, NUM_CHANNELS)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(wide, out / WIDENED)
    rec = {
        "source": {"url": NANO_URL, "sha256": digest, "licence": "Apache-2.0"},
        "stem_key": stem_key(wide),
        "num_channels": NUM_CHANNELS,
        "init": "RGB filters copied unchanged; height filter all zeros",
        "widened_sha256": sha256_file(out / WIDENED),
    }
    (out / "widened_checkpoint.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print("PREPARED", json.dumps(rec), flush=True)


def stage_train(args: argparse.Namespace) -> None:
    from rfdetr import RFDETRSegNano

    arm = ARMS[args.arm]
    data = Path(args.data) / arm.name
    run_dir = Path(args.out) / arm.name
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {**TRAIN, **({"epochs": args.epochs} if args.epochs else {})}
    model = RFDETRSegNano(
        pretrain_weights=str(Path(args.out) / WIDENED),
        num_channels=NUM_CHANNELS,
        resolution=RESOLUTION,
    )
    t0 = time.perf_counter()
    if args.budget_hours_per_arm > 0:
        threading.Thread(
            target=_watchdog,
            args=(run_dir, int(settings["epochs"]), args.budget_hours_per_arm, t0),
            daemon=True,
        ).start()
    model.train(
        dataset_dir=str(data),
        output_dir=str(run_dir),
        device=args.device,
        notes={"arm": arm.name, "spec": "docs/specs/r2-distillation-and-motion-training.md"},
        **settings,
    )
    meta = {
        "arm": arm.name,
        "settings": settings,
        "resolution": RESOLUTION,
        "num_channels": NUM_CHANNELS,
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "debug_epochs_override": args.epochs or None,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("TRAINED", arm.name, meta["wall_seconds"], flush=True)


def _watchdog(run_dir: Path, epochs: int, budget_h: float, t0: float) -> None:
    """Stop the run if the first epoch projects the arm past its share of the budget.

    Spec R2 §5: the time to the first validation row (setup included, so the projection is
    conservative) times the epoch count must stay within ``budget_h``; otherwise the job
    writes ``BUDGET_STOP.json`` and exits so the owner can decide.
    """
    path = run_dir / "metrics.csv"
    while True:
        time.sleep(15)
        if path.exists() and any(r["val"] for r in [read_curves(path)]):
            break
    first = time.perf_counter() - t0
    projected_h = first * epochs / 3600.0
    rec = {"first_epoch_s": round(first, 1), "epochs": epochs, "projected_h": projected_h}
    print("EPOCH_TIME", json.dumps(rec), flush=True)
    if projected_h > budget_h:
        rec["budget_h"] = budget_h
        (run_dir / "BUDGET_STOP.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print("BUDGET_STOP", json.dumps(rec), flush=True)
        os._exit(4)


def read_curves(metrics_csv: Path) -> dict[str, list[dict[str, float]]]:
    """Per-epoch validation rows (with global step) and mean train loss from ``metrics.csv``."""
    val: dict[int, dict[str, float]] = {}
    train: dict[int, list[float]] = {}
    with open(metrics_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row.get("epoch"):
                continue
            ep = int(float(row["epoch"]))
            for k, v in row.items():
                if not v or k == "epoch":
                    continue
                x = float(v)
                if not math.isfinite(x):
                    continue
                if k.startswith("val/"):
                    val.setdefault(ep, {})[k] = x
                    val[ep]["step"] = float(row["step"])
                elif k.startswith("train/loss"):
                    train.setdefault(ep, []).append(x)
    return {
        "val": [{"epoch": e, **val[e]} for e in sorted(val)],
        "train_loss": [{"epoch": e, "mean": sum(v) / len(v)} for e, v in sorted(train.items())],
    }


SELECT_KEY = "val/ema_segm_mAP_50_95"  # with use_ema the vendor scores the EMA weights


def selection(curves: dict[str, list[dict[str, float]]], ckpt: dict[str, Any]) -> dict[str, Any]:
    """The validation row of the vendor's selected checkpoint.

    The checkpoint's ``global_step`` counts optimizer steps done; the CSV logs the index of the
    last step, so the matching row is the latest one at or before ``global_step``. The vendor's
    choice is authoritative; the curve's own arg-max is recorded as a check.
    """
    step = int(ckpt["global_step"])
    rows = [r for r in curves["val"] if int(r["step"]) <= step]
    if not rows:
        raise ValueError(f"no validation row at or before the checkpoint's step {step}")
    rows = [max(rows, key=lambda r: r["step"])]
    best = max(curves["val"], key=lambda r: r.get(SELECT_KEY, -1.0))
    return {
        "source": ckpt.get("best_total_source"),
        "global_step": step,
        "epoch": int(rows[0]["epoch"]),
        "val_metrics": rows[0],
        "curve_argmax_epoch": int(best["epoch"]),
        "consistent_with_curve": int(best["epoch"]) == int(rows[0]["epoch"]),
    }


def stage_summarise(args: argparse.Namespace) -> None:
    arm = ARMS[args.arm]
    run_dir = Path(args.out) / arm.name
    curves = read_curves(run_dir / "metrics.csv")
    best_ckpt = run_dir / "checkpoint_best_total.pth"
    rec = {
        "provenance": collect_provenance(use_gpu=torch.cuda.is_available(), repo_dir=str(REPO)),
        "arm": arm.name,
        "motion": arm.motion,
        "labels": arm.labels,
        "run_meta": json.loads((run_dir / "run_meta.json").read_text()),
        "widened_checkpoint": json.loads((Path(args.out) / "widened_checkpoint.json").read_text()),
        "dataset_manifest_sha256": sha256_file(Path(args.data) / "dataset_manifest.json"),
        "selection": {
            "rule": "vendor best-on-validation by mask mAP@50:95 (EMA weights), the same rule "
            "for every arm; validation = clean val_tune + one motion draw each, GT masks",
            **selection(curves, torch.load(best_ckpt, map_location="cpu", weights_only=False)),
        },
        "checkpoint": {"file": best_ckpt.name, "sha256": sha256_file(best_ckpt)},
        "curves": curves,
    }
    out = Path(args.artifacts)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"train_{arm.name}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print("SUMMARISED", arm.name, json.dumps(rec["selection"]), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["prepare", "train", "summarise"])
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--ckpt", default="/content/ckpt/rf-detr-seg-nano.pt")
    ap.add_argument("--data", default="/content/r2")
    ap.add_argument("--out", default="/content/r2_runs")
    ap.add_argument("--artifacts", default="/content/out/r2")
    ap.add_argument("--epochs", type=int, default=0, help="debug only: override epochs")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument(
        "--budget-hours-per-arm",
        type=float,
        default=1.5,
        help="stop if the first epoch projects past this (0 = off); spec R2 §5",
    )
    args = ap.parse_args()
    if args.stage != "prepare" and not args.arm:
        ap.error("--arm is required")
    {"prepare": stage_prepare, "train": stage_train, "summarise": stage_summarise}[args.stage](args)


if __name__ == "__main__":
    main()
