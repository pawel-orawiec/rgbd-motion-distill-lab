"""Per-sample random draws for R2 training data (spec R2 §4).

Draws are hash-derived from a namespace that is disjoint from the frozen R1 stress seeds, so
no training sample can reproduce a ``test_eval`` (or ``val_tune``) stress condition. The static
and motion-aware arms share every depth-augmentation draw and differ only in motion.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig
from rgbd_lab.data.stress import frame_belt_dir, normal, uniform
from rgbd_lab.distill.height import height_channel
from rgbd_lab.physics.camera import Camera
from rgbd_lab.physics.motion import MotionParams, add_stereo_depth_noise
from rgbd_lab.stress.replay import fuse_rgb, moving_rgb

Namespace = Literal["rgbd-r2-train", "rgbd-r2-val"]
NAMESPACES: tuple[Namespace, ...] = ("rgbd-r2-train", "rgbd-r2-val")

# Index of each uniform/normal draw within a sample seed (never reorder: it changes the data).
_K_STATIC, _K_SPEED, _K_TAU, _K_TRO, _K_TEXP, _K_YAW, _K_COMP = range(7)
_K_EST_TAU, _K_EST_TRO, _K_EST_V = 7, 8, 9
_K_NOISE, _K_DROP = 10, 11


@dataclass(frozen=True)
class DrawConfig:
    p_static: float = 0.2
    speed_mm_s: tuple[float, float] = (50.0, 250.0)
    tau_dc_s: tuple[float, float] = (0.0, 1.0 / 30.0)
    t_ro_s: tuple[float, float] = (0.020, 0.030)
    t_exp_s: tuple[float, float] = (0.002, 0.008)
    yaw_max_deg: float = 15.0
    p_compensate: float = 0.5
    sigma_tau_s: float = 0.001
    sigma_t_ro_s: float = 0.0005
    sigma_speed_rel: float = 0.02
    # Depth augmentation, shared by every arm: active-stereo disparity noise + edge dropout.
    stereo_baseline_mm: float = 50.0
    sigma_disp_px: float = 0.1
    noise_scale_max: float = 1.0
    edge_jump_mm: float = 10.0
    dropout_max: float = 0.3
    blur_max_step_px: float = 0.5


DEFAULT_DRAW = DrawConfig()


def sample_seed(ns: Namespace, eval_sha: str, scene: int, im_id: int, k: int) -> str:
    """64-bit seed (16 hex digits) of one training/validation sample."""
    if ns not in NAMESPACES:
        raise ValueError(f"unknown namespace {ns!r}")
    return hashlib.sha256(f"{ns}|{eval_sha}|{scene}|{im_id}|{k}".encode()).hexdigest()[:16]


NAMESPACE_SPLIT: dict[str, str] = {"rgbd-r2-train": "train_distill", "rgbd-r2-val": "val_tune"}


def plan_samples(
    eval_lock: Mapping[str, Any], ns: Namespace, k_per_frame: int
) -> list[dict[str, Any]]:
    """Every sample ``(scene, im_id, k, seed)`` of a namespace, from its one allowed split.

    Training samples come only from ``train_distill`` and validation samples only from
    ``val_tune``; ``test_eval`` can never be planned.
    """
    split = NAMESPACE_SPLIT[ns]
    sha = str(eval_lock["content_sha256"])
    out = []
    for fr in eval_lock["splits"][split]["frames"]:
        scene, im_id = int(fr["scene"]), int(fr["im_id"])
        for k in range(k_per_frame):
            out.append(
                {
                    "scene": scene,
                    "im_id": im_id,
                    "k": k,
                    "seed": sample_seed(ns, sha, scene, im_id, k),
                }
            )
    return out


def _lerp(r: tuple[float, float], u: float) -> float:
    return r[0] + (r[1] - r[0]) * u


@dataclass(frozen=True)
class SampleDraw:
    seed: str
    true: MotionParams  # speed 0 for static samples
    estimated: MotionParams | None  # set only when the moving RGB is per-row compensated
    depth_noise_scale: float
    depth_dropout_p: float

    @property
    def moving(self) -> bool:
        return self.true.speed_mm_s > 0

    def torch_seed(self) -> int:
        return int(self.seed, 16) & 0x7FFF_FFFF_FFFF_FFFF


def draw_sample(
    seed: str,
    plane_normal: tuple[float, float, float],
    *,
    motion: bool,
    allow_compensation: bool = True,
    cfg: DrawConfig = DEFAULT_DRAW,
) -> SampleDraw:
    """Motion (if ``motion``) and depth-augmentation parameters of one sample.

    The depth draws use the same seed indices whatever ``motion`` is, so the static arm and
    the motion-aware arm get identical depth augmentation for the same sample.
    """
    noise = cfg.noise_scale_max * uniform(seed, _K_NOISE)
    drop = cfg.dropout_max * uniform(seed, _K_DROP)
    static = MotionParams(speed_mm_s=0.0)
    if not motion or uniform(seed, _K_STATIC) < cfg.p_static:
        return SampleDraw(seed, static, None, noise, drop)
    yaw = cfg.yaw_max_deg * (2.0 * uniform(seed, _K_YAW) - 1.0)
    true = MotionParams(
        speed_mm_s=_lerp(cfg.speed_mm_s, uniform(seed, _K_SPEED)),
        belt_dir=frame_belt_dir(plane_normal, yaw),
        tau_dc_s=_lerp(cfg.tau_dc_s, uniform(seed, _K_TAU)),
        t_ro_s=_lerp(cfg.t_ro_s, uniform(seed, _K_TRO)),
        t_exp_s=_lerp(cfg.t_exp_s, uniform(seed, _K_TEXP)),
    )
    est = None
    if allow_compensation and uniform(seed, _K_COMP) < cfg.p_compensate:
        est = replace(
            true,
            tau_dc_s=true.tau_dc_s + cfg.sigma_tau_s * normal(seed, _K_EST_TAU),
            t_ro_s=true.t_ro_s + cfg.sigma_t_ro_s * normal(seed, _K_EST_TRO),
            speed_mm_s=true.speed_mm_s * (1.0 + cfg.sigma_speed_rel * normal(seed, _K_EST_V)),
        )
    return SampleDraw(seed, true, est, noise, drop)


def augment_depth(
    depth_mm: NDArray[np.floating], cam: Camera, d: SampleDraw, cfg: DrawConfig = DEFAULT_DRAW
) -> NDArray[np.float32]:
    """Sensor depth of one sample: stereo noise and edge dropout from the sample's own seed."""
    t = torch.from_numpy(np.asarray(depth_mm, dtype=np.float32))
    if d.depth_noise_scale <= 0 and d.depth_dropout_p <= 0:
        return t.numpy()
    gen = torch.Generator(device="cpu").manual_seed(d.torch_seed())
    out = add_stereo_depth_noise(
        t,
        focal_px=cam.fx,
        baseline_mm=cfg.stereo_baseline_mm,
        sigma_disp_px=cfg.sigma_disp_px * d.depth_noise_scale,
        edge_jump_mm=cfg.edge_jump_mm,
        edge_dropout_p=d.depth_dropout_p,
        generator=gen,
    )
    arr: NDArray[np.float32] = out.numpy()
    return arr


def sample_rgb(
    rgb: NDArray[np.uint8],
    depth_mm: NDArray[np.floating],
    sensor_depth_mm: NDArray[np.floating],
    cam: Camera,
    d: SampleDraw,
    *,
    cfg: DrawConfig = DEFAULT_DRAW,
    device: torch.device | str = "cpu",
) -> NDArray[np.uint8]:
    """The RGB the student sees for one sample (on the depth grid, at the RGB's own time).

    The moving frame is rendered from the recorded (scene) depth; the optional compensation
    uses the *sensor* depth and the *estimated* timing, as a deployed system would.
    """
    if not d.moving:
        return rgb
    mov = moving_rgb(
        rgb, depth_mm, cam, d.true, blur_max_step_px=cfg.blur_max_step_px, device=device
    )
    if d.estimated is None:
        return mov
    return fuse_rgb(
        mov,
        sensor_depth_mm,
        cam,
        mode="per_row",
        estimated=d.estimated,
        true_params=d.true,
        device=device,
    )


def render_rgbh(
    rgb: NDArray[np.uint8],
    depth_mm: NDArray[np.floating],
    cam: Camera,
    d: SampleDraw,
    plane_cfg: DepthBaselineConfig,
    *,
    cfg: DrawConfig = DEFAULT_DRAW,
    device: torch.device | str = "cpu",
) -> NDArray[np.uint8]:
    """The ``(H, W, 4)`` uint8 student input: sample RGB + height above the plane (sensor depth)."""
    sensor = augment_depth(depth_mm, cam, d, cfg)
    h = height_channel(torch.from_numpy(sensor), cam, plane_cfg)
    img = sample_rgb(rgb, depth_mm, sensor, cam, d, cfg=cfg, device=device)
    out: NDArray[np.uint8] = np.dstack([img, h])
    return out
