"""R2 distillation building blocks (CPU only): draws, seeds, height channel, RLE, stem widening."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig
from rgbd_lab.distill.coco import (
    annotations_for_image,
    bbox_xywh,
    coco_dataset,
    mask_to_rle,
    rle_to_mask,
)
from rgbd_lab.distill.draws import (
    DEFAULT_DRAW,
    augment_depth,
    draw_sample,
    plan_samples,
    render_rgbh,
    sample_seed,
)
from rgbd_lab.distill.height import decode_height_u8, encode_height_u8, height_above_plane
from rgbd_lab.distill.stem import stem_key, widen_stem_zero
from rgbd_lab.physics.camera import Camera

REPO = Path(__file__).resolve().parents[1]
EVAL_LOCK = REPO / "benchmarks/frozen/rgbd-eval-v1.lock.json"
STRESS_LOCK = REPO / "benchmarks/frozen/motion-stress-v1.lock.json"
PLANE_N = (0.0, 0.0, -1.0)


def test_training_seeds_disjoint_from_frozen_stress_seeds() -> None:
    lock = json.loads(EVAL_LOCK.read_text())
    stress = json.loads(STRESS_LOCK.read_text())
    frozen = {c["seed"] for split in stress["frames"].values() for f in split for c in f["cells"]}
    train = plan_samples(lock, "rgbd-r2-train", 4)
    val = plan_samples(lock, "rgbd-r2-val", 1)
    assert len(train) == 4 * len(lock["splits"]["train_distill"]["frames"])
    train_seeds = {s["seed"] for s in train}
    val_seeds = {s["seed"] for s in val}
    assert len(train_seeds) == len(train) and len(val_seeds) == len(val)
    assert not train_seeds & frozen and not val_seeds & frozen and not train_seeds & val_seeds
    test_scenes = set(lock["splits"]["test_eval"]["scenes"])
    assert not {s["scene"] for s in train} & test_scenes
    assert {s["scene"] for s in val} == set(lock["splits"]["val_tune"]["scenes"])


def test_unknown_namespace_rejected() -> None:
    with pytest.raises(ValueError):
        sample_seed("rgbd-r1", "x", 1, 0, 0)  # type: ignore[arg-type]


def test_draws_deterministic_and_arms_share_depth_augmentation() -> None:
    seeds = [sample_seed("rgbd-r2-train", "abc", 1, i, k) for i in range(200) for k in range(2)]
    n_static = 0
    for s in seeds:
        m1 = draw_sample(s, PLANE_N, motion=True)
        assert m1 == draw_sample(s, PLANE_N, motion=True)
        st = draw_sample(s, PLANE_N, motion=False)
        assert not st.moving and st.estimated is None
        assert (st.depth_noise_scale, st.depth_dropout_p) == (
            m1.depth_noise_scale,
            m1.depth_dropout_p,
        )
        if not m1.moving:
            n_static += 1
            continue
        lo, hi = DEFAULT_DRAW.speed_mm_s
        assert lo <= m1.true.speed_mm_s <= hi
        assert 0.0 <= m1.true.tau_dc_s <= 1.0 / 30.0
        assert 0.020 <= m1.true.t_ro_s <= 0.030
        assert abs(float(np.linalg.norm(m1.true.belt_dir)) - 1.0) < 1e-9
        assert abs(m1.true.belt_dir[2]) < 1e-9  # in the support plane (normal = -z)
    assert 0.1 < n_static / len(seeds) < 0.3
    comp = [draw_sample(s, PLANE_N, motion=True).estimated is not None for s in seeds]
    assert 0.3 < sum(comp) / len(comp) < 0.5  # 0.5 of the 0.8 moving share
    none_ok = [draw_sample(s, PLANE_N, motion=True, allow_compensation=False) for s in seeds]
    assert all(d.estimated is None for d in none_ok)


def _scene() -> tuple[Camera, np.ndarray, np.ndarray]:
    cam = Camera(fx=500.0, fy=500.0, cx=31.5, cy=23.5, width=64, height=48)
    depth = np.full((48, 64), 500.0, np.float32)
    depth[16:32, 20:40] = 480.0  # a 20 mm tall block on a fronto-parallel plane
    rgb = np.zeros((48, 64, 3), np.uint8)
    rgb[..., 0] = np.arange(64, dtype=np.uint8)[None] * 3
    rgb[16:32, 20:40] = 200
    return cam, depth, rgb


def test_height_channel_of_block() -> None:
    cam, depth, _ = _scene()
    h, valid, plane = height_above_plane(torch.from_numpy(depth), cam, DepthBaselineConfig())
    assert valid.all()
    assert float(plane[2]) < 0  # normal points to the camera
    code = encode_height_u8(h, valid)
    assert code.dtype == np.uint8
    assert np.allclose(decode_height_u8(code)[20:28, 24:36], 20.0, atol=0.5)
    assert np.all(code[:8] == 0)
    tall = encode_height_u8(torch.full((2, 2), 500.0), torch.tensor([[True, False], [True, True]]))
    assert tall.tolist() == [[255, 0], [255, 255]]


def test_render_static_is_clean_rgb_plus_height() -> None:
    cam, depth, rgb = _scene()
    d = draw_sample(sample_seed("rgbd-r2-train", "abc", 1, 0, 0), PLANE_N, motion=False)
    d0 = type(d)(d.seed, d.true, None, 0.0, 0.0)  # no depth augmentation
    out = render_rgbh(rgb, depth, cam, d0, DepthBaselineConfig())
    assert out.shape == (48, 64, 4) and out.dtype == np.uint8
    assert np.array_equal(out[..., :3], rgb)
    assert out[24, 30, 3] == 40  # 20 mm at 0.5 mm per level


def test_render_moving_changes_rgb_not_height_grid() -> None:
    cam, depth, rgb = _scene()
    seed = next(
        s
        for s in (sample_seed("rgbd-r2-train", "abc", 2, i, 0) for i in range(100))
        if draw_sample(s, PLANE_N, motion=True).moving
    )
    d = draw_sample(seed, PLANE_N, motion=True)
    d = type(d)(d.seed, d.true, d.estimated, 0.0, 0.0)
    out = render_rgbh(rgb, depth, cam, d, DepthBaselineConfig())
    assert not np.array_equal(out[..., :3], rgb)
    assert out[24, 30, 3] == 40  # labels and height stay at depth time


def test_depth_augmentation_reproducible() -> None:
    cam, depth, _ = _scene()
    d = draw_sample(sample_seed("rgbd-r2-train", "abc", 1, 3, 1), PLANE_N, motion=False)
    d = type(d)(d.seed, d.true, None, 1.0, 0.3)
    a, b = augment_depth(depth, cam, d), augment_depth(depth, cam, d)
    assert np.array_equal(a, b) and not np.array_equal(a, depth)
    assert (a == 0).sum() > 0  # some edge pixels dropped


@pytest.mark.parametrize("first", [False, True])
def test_rle_round_trip(first: bool) -> None:
    rng = np.random.default_rng(0)
    m = rng.random((7, 9)) > 0.6
    m[0, 0] = first
    rle = mask_to_rle(m)
    assert rle["size"] == [7, 9] and sum(rle["counts"]) == 63
    assert (rle["counts"][0] == 0) == first
    assert np.array_equal(rle_to_mask(rle), m)
    # column-major: the first run covers rows of column 0
    col = np.zeros((3, 2), bool)
    col[:, 1] = True
    assert mask_to_rle(col)["counts"] == [3, 3]


def test_coco_annotations() -> None:
    m1 = np.zeros((5, 6), bool)
    m1[1:3, 2:5] = True
    anns = annotations_for_image(
        7, [m1, np.zeros((5, 6), bool)], first_ann_id=10, scores=[0.9, 0.1]
    )
    assert len(anns) == 1
    a = anns[0]
    assert a["id"] == 10 and a["image_id"] == 7 and a["area"] == 6.0 and a["score"] == 0.9
    assert a["bbox"] == bbox_xywh(m1) == [2.0, 1.0, 3.0, 2.0]
    img = {"id": 7, "file_name": "x.png", "width": 6, "height": 5}
    ds = coco_dataset([img], anns, {"v": 1})
    assert ds["categories"][0]["name"] == "part"
    with pytest.raises(ValueError):
        coco_dataset([img, img], anns, {})
    with pytest.raises(ValueError):
        coco_dataset([{**img, "id": 8}], anns, {})


def test_widened_stem_matches_rgb_response() -> None:
    torch.manual_seed(0)
    w = torch.randn(8, 3, 4, 4)
    key = "backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight"
    ckpt: dict[str, Any] = {"model": {key: w, "other": torch.ones(2)}, "args": {"x": 1}}
    out = widen_stem_zero(ckpt, 4)
    assert stem_key(out) == key and out["args"] == {"x": 1}
    w4 = out["model"][key]
    assert w4.shape == (8, 4, 4, 4) and torch.equal(w4[:, :3], w) and not w4[:, 3].any()
    x = torch.randn(1, 3, 12, 12)
    h = torch.rand(1, 1, 12, 12)
    torch.testing.assert_close(
        F.conv2d(torch.cat([x, h], 1), w4, stride=4), F.conv2d(x, w, stride=4)
    )
    assert ckpt["model"][key].shape[1] == 3  # input untouched
    flat = widen_stem_zero({key: w}, 5)
    assert flat[key].shape[1] == 5
    with pytest.raises(KeyError):
        widen_stem_zero({"a": w})
    with pytest.raises(ValueError):
        widen_stem_zero({key: w4})


def _tiny_bop(tmp: Path) -> dict[str, Any]:
    from PIL import Image

    from rgbd_lab.data.bop import sha256_file

    sd = tmp / "test_primesense" / "000001"
    for d in ("rgb", "depth", "mask_visib"):
        (sd / d).mkdir(parents=True)
    Image.fromarray(np.full((4, 6, 3), 9, np.uint8)).save(sd / "rgb/000000.png")
    Image.fromarray(np.full((4, 6), 5000, np.uint16)).save(sd / "depth/000000.png")
    for i in range(2):
        m = np.zeros((4, 6), np.uint8)
        m[i, :] = 255
        Image.fromarray(m).save(sd / f"mask_visib/000000_{i:06d}.png")
    cam = {
        "0": {
            "cam_K": [100, 0, 3, 0, 100, 2, 0, 0, 1],
            "depth_scale": 0.1,
            "elev": 60,
            "cam_R_w2c": [1, 0, 0, 0, -1, 0, 0, 0, -1],
            "cam_t_w2c": [0, 0, 500],
        }
    }
    info = {
        "0": [{"px_count_visib": 6, "visib_fract": 0.05}, {"px_count_visib": 0, "visib_fract": 0}]
    }
    (sd / "scene_camera.json").write_text(json.dumps(cam))
    (sd / "scene_gt_info.json").write_text(json.dumps(info))
    rec: dict[str, Any] = {
        "scene": 1,
        "im_id": 0,
        "rgb": "test_primesense/000001/rgb/000000.png",
        "depth": "test_primesense/000001/depth/000000.png",
    }
    rec["rgb_sha256"] = sha256_file(tmp / rec["rgb"])
    rec["depth_sha256"] = sha256_file(tmp / rec["depth"])
    return {
        "dataset": {"split_dir": "test_primesense", "image_size_wh": [6, 4]},
        "splits": {"train_distill": {"frames": [rec]}},
    }


def test_train_frames_from_bop(tmp_path: Path) -> None:
    from rgbd_lab.distill.frames import FrameIntegrityError, train_frames

    lock = _tiny_bop(tmp_path)
    (fr,) = train_frames(lock, tmp_path)
    fr.verify()
    assert fr.key == "000001/000000" and fr.cam.fx == 100.0 and fr.cam.width == 6
    assert np.allclose(fr.depth(), 500.0) and fr.rgb().shape == (4, 6, 3)
    (m,) = fr.gt_masks()  # the instance with 0 visible pixels is skipped
    assert m[0].all() and not m[1:].any() and fr.gt_visib_fracts == (0.05,)
    assert fr.support_plane == (0.0, 0.0, -1.0, 500.0)  # table 500 mm away, normal to camera
    with pytest.raises(ValueError):
        train_frames(lock, tmp_path, split="test_eval")
    (tmp_path / fr.rgb_rel).write_bytes(b"tampered")
    with pytest.raises(FrameIntegrityError):
        fr.verify()
