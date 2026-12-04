"""``train_distill`` frames for R2 (the lockfile stores only paths and hashes for them).

Camera intrinsics, depth scale and the visible GT masks come from the BOP scene files at load
time; RGB and depth bytes are checked against the lockfile's SHA-256 before use.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rgbd_lab.data.bop import BopScene, load_depth_mm, load_mask, load_rgb, sha256_file
from rgbd_lab.physics.camera import Camera


class FrameIntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class TrainFrame:
    root: Path
    scene: int
    im_id: int
    rgb_rel: str
    depth_rel: str
    rgb_sha256: str
    depth_sha256: str
    cam: Camera
    depth_scale: float
    gt_mask_rels: tuple[str, ...]  # visible instances only (px_count_visib > 0)

    @property
    def key(self) -> str:
        return f"{self.scene:06d}/{self.im_id:06d}"

    def verify(self) -> None:
        for rel, sha in ((self.rgb_rel, self.rgb_sha256), (self.depth_rel, self.depth_sha256)):
            if sha256_file(self.root / rel) != sha:
                raise FrameIntegrityError(f"{rel}: SHA-256 differs from the lockfile")

    def rgb(self) -> NDArray[np.uint8]:
        return load_rgb(self.root, self.rgb_rel)

    def depth(self) -> NDArray[np.float32]:
        return load_depth_mm(self.root, self.depth_rel, self.depth_scale)

    def gt_masks(self) -> list[NDArray[np.bool_]]:
        return [load_mask(self.root, r) for r in self.gt_mask_rels]


def train_frames(
    lock: dict[str, Any], root: str | Path, split: str = "train_distill"
) -> list[TrainFrame]:
    if split != "train_distill":
        raise ValueError("R2 training data comes from train_distill only")
    root = Path(root)
    split_dir = str(lock["dataset"]["split_dir"])
    w, h = (int(x) for x in lock["dataset"]["image_size_wh"])
    scenes: dict[int, BopScene] = {}
    out = []
    for rec in lock["splits"][split]["frames"]:
        s, im = int(rec["scene"]), int(rec["im_id"])
        sc = scenes.setdefault(s, BopScene(root, split_dir, s))
        cam = sc.camera()[str(im)]
        infos = sc.gt_info()[str(im)]
        masks = tuple(
            sc.mask_visib_rel(im, i) for i, info in enumerate(infos) if info["px_count_visib"] > 0
        )
        out.append(
            TrainFrame(
                root=root,
                scene=s,
                im_id=im,
                rgb_rel=rec["rgb"],
                depth_rel=rec["depth"],
                rgb_sha256=rec["rgb_sha256"],
                depth_sha256=rec["depth_sha256"],
                cam=Camera.from_k(cam["cam_K"], w, h),
                depth_scale=float(cam["depth_scale"]),
                gt_mask_rels=masks,
            )
        )
    return out
