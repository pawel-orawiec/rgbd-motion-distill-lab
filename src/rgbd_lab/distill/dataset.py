"""R2 datasets in RF-DETR's COCO layout (spec R2 §3-§5).

Layout under one output root::

    labels/scene_<id>.jsonl        Teacher masks per train_distill frame (RLE + scores)
    valid/                         shared validation set: clean val_tune + one motion draw each
    <arm>/train/                   RGBA PNGs (RGB + height) and _annotations.coco.json
    <arm>/valid -> ../valid        every arm validates on the same files
    <arm>/test  -> ../valid        the vendor trainer requires a "test" folder; it is the
                                   validation set again and never ``test_eval``

``student_gt_ref`` sees exactly the images of ``student_static`` (same draws, no motion), so
its train folder holds symlinks to them and only the annotations differ.
"""

from __future__ import annotations

import json
import os
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig
from rgbd_lab.data.bop import sha256_file, sha256_json
from rgbd_lab.distill.coco import annotations_for_image, coco_dataset, mask_to_rle, rle_to_mask
from rgbd_lab.distill.draws import (
    DEFAULT_DRAW,
    DrawConfig,
    SampleDraw,
    draw_sample,
    render_rgbh,
    sample_seed,
)
from rgbd_lab.distill.frames import DistillFrame
from rgbd_lab.physics.motion import MotionParams

ANN_FILE = "_annotations.coco.json"
VALID_DIR = "valid"
LABELS_DIR = "labels"


@dataclass(frozen=True)
class Arm:
    name: str
    motion: bool
    labels: Literal["teacher", "gt"]
    shares_images_with: str | None = None


ARMS: dict[str, Arm] = {
    "student_static": Arm("student_static", motion=False, labels="teacher"),
    "student_motion_aware": Arm("student_motion_aware", motion=True, labels="teacher"),
    "student_gt_ref": Arm(
        "student_gt_ref", motion=False, labels="gt", shares_images_with="student_static"
    ),
}


def image_name(scene: int, im_id: int, tag: str) -> str:
    return f"{scene:06d}_{im_id:06d}_{tag}.png"


def save_png(path: Path, img: NDArray[np.uint8]) -> None:
    """Lossless PNG; RGBA for 4-channel input. Fast compression: the bytes are never reused."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, compress_level=1)


# ----------------------------------------------------------------------------- labels


def label_line(
    scene: int, im_id: int, masks: Sequence[NDArray[np.bool_]], scores: Sequence[float]
) -> dict[str, Any]:
    if len(masks) != len(scores):
        raise ValueError("one score per mask")
    return {
        "scene": int(scene),
        "im_id": int(im_id),
        "masks": [mask_to_rle(m) for m in masks],
        "scores": [round(float(s), 5) for s in scores],
    }


def labels_path(root: Path, scene: int) -> Path:
    return root / LABELS_DIR / f"scene_{scene:06d}.jsonl"


def done_label_keys(root: Path) -> set[tuple[int, int]]:
    """Frames already labelled (a restarted labelling run skips them)."""
    keys: set[tuple[int, int]] = set()
    for p in sorted((root / LABELS_DIR).glob("scene_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                keys.add((int(d["scene"]), int(d["im_id"])))
    return keys


def read_labels(root: Path) -> dict[tuple[int, int], dict[str, Any]]:
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for p in sorted((root / LABELS_DIR).glob("scene_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                key = (int(d["scene"]), int(d["im_id"]))
                if key in out:
                    raise ValueError(f"frame {key} labelled twice")
                out[key] = d
    return out


def sort_label_files(root: Path) -> None:
    """Rewrite each scene file in ``im_id`` order, so its hash does not depend on run order."""
    for p in sorted((root / LABELS_DIR).glob("scene_*.jsonl")):
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        lines.sort(key=lambda ln: int(json.loads(ln)["im_id"]))
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def file_set_manifest(paths: Iterable[Path], base: Path) -> dict[str, Any]:
    files = {str(p.relative_to(base)): sha256_file(p) for p in sorted(paths)}
    return {"n_files": len(files), "files": files, "set_sha256": sha256_json(files)}


def label_manifest(root: Path, expected: Iterable[tuple[int, int]]) -> dict[str, Any]:
    """SHA-256 of every label file and of the set; fails if any expected frame is missing."""
    labels = read_labels(root)
    missing = sorted(set(expected) - set(labels))
    if missing:
        raise ValueError(f"{len(missing)} frames have no labels, e.g. {missing[:3]}")
    man = file_set_manifest((root / LABELS_DIR).glob("scene_*.jsonl"), root)
    n_inst = [len(d["masks"]) for d in labels.values()]
    man.update(
        {
            "n_frames": len(labels),
            "n_instances": int(sum(n_inst)),
            "instances_per_frame": {
                "mean": round(float(np.mean(n_inst)), 3) if n_inst else 0.0,
                "max": int(max(n_inst, default=0)),
                "n_empty_frames": int(sum(n == 0 for n in n_inst)),
            },
        }
    )
    return man


# ----------------------------------------------------------------------------- splits


class SplitWriter:
    """Collects images and annotations of one COCO split folder.

    PNG encoding runs on a small thread pool (Pillow releases the GIL while compressing), at
    most ``max_pending`` images ahead of the caller; the files are byte-identical to a serial
    write. ``close`` waits for every write and re-raises the first error.
    """

    def __init__(self, folder: Path, *, workers: int = 8, max_pending: int = 64) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.images: list[dict[str, Any]] = []
        self.annotations: list[dict[str, Any]] = []
        self._pool = ThreadPoolExecutor(max_workers=workers) if workers > 0 else None
        self._pending: deque[Future[None]] = deque()
        self._max_pending = max_pending

    def _write(self, dst: Path, image: NDArray[np.uint8]) -> None:
        if self._pool is None:
            save_png(dst, image)
            return
        self._pending.append(self._pool.submit(save_png, dst, image))
        while len(self._pending) > self._max_pending:
            self._pending.popleft().result()

    def _drain(self) -> None:
        try:
            while self._pending:
                self._pending.popleft().result()
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)

    def add(
        self,
        name: str,
        image: NDArray[np.uint8] | Path,
        masks: Sequence[NDArray[np.bool_]],
        *,
        crowd: Sequence[bool] | None = None,
        scores: Sequence[float] | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        dst = self.folder / name
        if isinstance(image, Path):  # share an already rendered image
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            os.symlink(os.path.relpath(image, self.folder), dst)
            h, w = Image.open(dst).size[::-1]
        else:
            self._write(dst, image)
            h, w = image.shape[:2]
        image_id = len(self.images) + 1
        self.images.append(
            {"id": image_id, "file_name": name, "width": int(w), "height": int(h), **(meta or {})}
        )
        self.annotations += annotations_for_image(
            image_id, masks, len(self.annotations) + 1, scores=scores, crowd=crowd
        )

    def close(self, info: Mapping[str, Any]) -> dict[str, Any]:
        self._drain()
        ds = coco_dataset(self.images, self.annotations, dict(info))
        path = self.folder / ANN_FILE
        path.write_text(json.dumps(ds, separators=(",", ":")), encoding="utf-8")
        return {
            "folder": str(self.folder.name),
            "n_images": len(self.images),
            "n_annotations": len(self.annotations),
            "n_crowd": int(sum(a["iscrowd"] for a in self.annotations)),
            "annotations_sha256": sha256_file(path),
        }


def _static(seed: str) -> SampleDraw:
    return SampleDraw(seed, MotionParams(speed_mm_s=0.0), None, 0.0, 0.0)


def _draw_meta(d: SampleDraw) -> dict[str, Any]:
    return {
        "seed": d.seed,
        "speed_mm_s": round(d.true.speed_mm_s, 4),
        "tau_dc_s": round(d.true.tau_dc_s, 6) if d.moving else 0.0,
        "compensated": d.estimated is not None,
        "depth_noise_scale": round(d.depth_noise_scale, 4),
        "depth_dropout_p": round(d.depth_dropout_p, 4),
    }


def gt_targets(
    fr: DistillFrame, min_valid_visib: float
) -> tuple[list[NDArray[np.bool_]], list[bool]]:
    """Visible GT masks; instances below the lock's visibility rule are ignore regions."""
    return fr.gt_masks(), [v < min_valid_visib for v in fr.gt_visib_fracts]


Progress = Callable[[int, int], None]


def build_valid(
    out: Path,
    frames: Sequence[DistillFrame],
    eval_sha: str,
    plane_cfg: DepthBaselineConfig,
    min_valid_visib: float,
    *,
    cfg: DrawConfig = DEFAULT_DRAW,
    device: str = "cpu",
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Clean ``val_tune`` frames plus one uncompensated motion draw each, with GT targets.

    The motion draw always moves (``p_static`` = 0) and is never compensated, so validation
    measures the hardest condition both arms share.
    """
    moving_cfg = replace(cfg, p_static=0.0)
    w = SplitWriter(out / VALID_DIR)
    for i, fr in enumerate(frames):
        fr.verify()
        rgb, depth = fr.rgb(), fr.depth()
        masks, crowd = gt_targets(fr, min_valid_visib)
        seed = sample_seed("rgbd-r2-val", eval_sha, fr.scene, fr.im_id, 0)
        plane_n = fr.support_plane[:3]
        draws = {
            "clean": _static(seed),
            "m0": draw_sample(seed, plane_n, motion=True, allow_compensation=False, cfg=moving_cfg),
        }
        for tag, d in draws.items():
            img = render_rgbh(rgb, depth, fr.cam, d, plane_cfg, cfg=cfg, device=device)
            meta = {"scene": fr.scene, "im_id": fr.im_id, "tag": tag, **_draw_meta(d)}
            w.add(image_name(fr.scene, fr.im_id, tag), img, masks, crowd=crowd, meta=meta)
        if progress:
            progress(i + 1, len(frames))
    return w.close({"split": "val_tune", "namespace": "rgbd-r2-val", "eval_sha": eval_sha})


def build_train_arm(
    out: Path,
    arm: Arm,
    frames: Sequence[DistillFrame],
    k_per_frame: int,
    eval_sha: str,
    plane_cfg: DepthBaselineConfig,
    min_valid_visib: float,
    labels: Mapping[tuple[int, int], Mapping[str, Any]] | None,
    *,
    cfg: DrawConfig = DEFAULT_DRAW,
    device: str = "cpu",
    progress: Progress | None = None,
) -> dict[str, Any]:
    """One arm's ``train`` folder: ``k_per_frame`` samples of every ``train_distill`` frame."""
    if arm.labels == "teacher" and labels is None:
        raise ValueError(f"{arm.name} needs Teacher labels")
    folder = out / arm.name / "train"
    shared = out / arm.shares_images_with / "train" if arm.shares_images_with else None
    w = SplitWriter(folder)
    for i, fr in enumerate(frames):
        if arm.labels == "gt":
            masks, crowd = gt_targets(fr, min_valid_visib)
            scores = None
        else:
            assert labels is not None
            lab = labels[(fr.scene, fr.im_id)]
            masks = [rle_to_mask(r) for r in lab["masks"]]
            crowd, scores = [False] * len(masks), list(lab["scores"])
        rgb = depth = None
        if shared is None:
            fr.verify()
            rgb, depth = fr.rgb(), fr.depth()
        for k in range(k_per_frame):
            seed = sample_seed("rgbd-r2-train", eval_sha, fr.scene, fr.im_id, k)
            d = draw_sample(seed, fr.support_plane[:3], motion=arm.motion, cfg=cfg)
            name = image_name(fr.scene, fr.im_id, f"k{k}")
            img: NDArray[np.uint8] | Path
            if shared is not None:
                img = shared / name
                if not img.exists():
                    raise FileNotFoundError(f"{arm.name} shares {img}, which is not rendered")
            else:
                assert rgb is not None and depth is not None
                img = render_rgbh(rgb, depth, fr.cam, d, plane_cfg, cfg=cfg, device=device)
            meta = {"scene": fr.scene, "im_id": fr.im_id, "k": k, **_draw_meta(d)}
            w.add(name, img, masks, crowd=crowd, scores=scores, meta=meta)
        if progress:
            progress(i + 1, len(frames))
    for sub in ("valid", "test"):
        link = out / arm.name / sub
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(os.path.join("..", VALID_DIR), link)
    return w.close(
        {
            "split": "train_distill",
            "arm": arm.name,
            "motion": arm.motion,
            "labels": arm.labels,
            "k_per_frame": k_per_frame,
            "namespace": "rgbd-r2-train",
            "eval_sha": eval_sha,
        }
    )
