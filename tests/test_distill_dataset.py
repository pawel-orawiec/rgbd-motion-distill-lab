"""R2 dataset assembly end to end on a tiny synthetic BOP scene (CPU only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from rgbd_lab.baselines.depth_geometric import DepthBaselineConfig
from rgbd_lab.data.bop import sha256_file
from rgbd_lab.distill.coco import rle_to_mask
from rgbd_lab.distill.dataset import (
    ANN_FILE,
    ARMS,
    SplitWriter,
    build_train_arm,
    build_valid,
    done_label_keys,
    label_line,
    label_manifest,
    labels_path,
    read_labels,
    sort_label_files,
)
from rgbd_lab.distill.frames import train_frames

W, H = 64, 48
SHA = "e" * 64


def _bop(tmp: Path, n_frames: int = 2) -> dict[str, Any]:
    sd = tmp / "test_primesense" / "000001"
    for d in ("rgb", "depth", "mask_visib"):
        (sd / d).mkdir(parents=True)
    cams, infos, recs = {}, {}, []
    for im in range(n_frames):
        depth = np.full((H, W), 5000, np.uint16)  # 500 mm in 0.1 mm units
        depth[16:32, 20 + im : 40 + im] = 4800  # 20 mm block
        rgb = np.zeros((H, W, 3), np.uint8)
        rgb[..., 0] = (np.arange(W, dtype=np.uint8) * 3)[None]
        rgb[16:32, 20 + im : 40 + im] = 200
        Image.fromarray(rgb).save(sd / f"rgb/{im:06d}.png")
        Image.fromarray(depth).save(sd / f"depth/{im:06d}.png")
        blk = np.zeros((H, W), np.uint8)
        blk[16:32, 20 + im : 40 + im] = 255
        sliver = np.zeros((H, W), np.uint8)
        sliver[0, :3] = 255
        Image.fromarray(blk).save(sd / f"mask_visib/{im:06d}_000000.png")
        Image.fromarray(sliver).save(sd / f"mask_visib/{im:06d}_000001.png")
        cams[str(im)] = {
            "cam_K": [500, 0, 31.5, 0, 500, 23.5, 0, 0, 1],
            "depth_scale": 0.1,
            "elev": 60,
            "cam_R_w2c": [1, 0, 0, 0, -1, 0, 0, 0, -1],
            "cam_t_w2c": [0, 0, 500],
        }
        infos[str(im)] = [
            {"px_count_visib": 320, "visib_fract": 0.9},
            {"px_count_visib": 3, "visib_fract": 0.02},
        ]
        rec: dict[str, Any] = {
            "scene": 1,
            "im_id": im,
            "rgb": f"test_primesense/000001/rgb/{im:06d}.png",
            "depth": f"test_primesense/000001/depth/{im:06d}.png",
        }
        rec["rgb_sha256"] = sha256_file(tmp / rec["rgb"])
        rec["depth_sha256"] = sha256_file(tmp / rec["depth"])
        recs.append(rec)
    (sd / "scene_camera.json").write_text(json.dumps(cams))
    (sd / "scene_gt_info.json").write_text(json.dumps(infos))
    return {
        "content_sha256": SHA,
        "dataset": {"split_dir": "test_primesense", "image_size_wh": [W, H]},
        "splits": {"train_distill": {"frames": recs}},
    }


def _teacher_labels(root: Path, frames: list[Any]) -> None:
    root.joinpath("labels").mkdir(parents=True, exist_ok=True)
    for fr in reversed(frames):  # out of order on purpose
        m = fr.gt_masks()[0]
        with open(labels_path(root, fr.scene), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(label_line(fr.scene, fr.im_id, [m], [0.8])) + "\n")


def test_labels_resume_sort_and_manifest(tmp_path: Path) -> None:
    lock = _bop(tmp_path / "data")
    frames = train_frames(lock, tmp_path / "data")
    out = tmp_path / "out"
    _teacher_labels(out, frames)
    assert done_label_keys(out) == {(1, 0), (1, 1)}
    sort_label_files(out)
    lines = labels_path(out, 1).read_text().splitlines()
    assert [json.loads(x)["im_id"] for x in lines] == [0, 1]
    man = label_manifest(out, [(1, 0), (1, 1)])
    assert man["n_frames"] == 2 and man["n_instances"] == 2 and man["n_files"] == 1
    with pytest.raises(ValueError):
        label_manifest(out, [(1, 0), (1, 1), (1, 2)])
    lab = read_labels(out)[(1, 1)]
    assert np.array_equal(rle_to_mask(lab["masks"][0]), frames[1].gt_masks()[0])
    with pytest.raises(ValueError):
        label_line(1, 0, [frames[0].gt_masks()[0]], [])


def test_build_all_arms_and_valid(tmp_path: Path) -> None:
    data = tmp_path / "data"
    lock = _bop(data)
    frames = train_frames(lock, data)
    out = tmp_path / "out"
    _teacher_labels(out, frames)
    labels = read_labels(out)
    cfg = DepthBaselineConfig()
    v = build_valid(out, frames, SHA, cfg, 0.1)  # tiny scene stands in for val_tune here
    assert v["n_images"] == 4 and v["n_crowd"] == 4  # 2 frames x (clean + m0) x 1 sliver
    summ = {}
    with pytest.raises(FileNotFoundError):
        build_train_arm(out, ARMS["student_gt_ref"], frames, 2, SHA, cfg, 0.1, None)
    for name in ("student_static", "student_motion_aware", "student_gt_ref"):
        summ[name] = build_train_arm(out, ARMS[name], frames, 2, SHA, cfg, 0.1, labels)
    for name, s in summ.items():
        assert s["n_images"] == 4
        ds = json.loads((out / name / "train" / ANN_FILE).read_text())
        assert [im["file_name"] for im in ds["images"]][:2] == [
            "000001_000000_k0.png",
            "000001_000000_k1.png",
        ]
        assert (out / name / "valid" / ANN_FILE).exists()
        assert (out / name / "test").resolve() == (out / "valid").resolve()
    assert summ["student_gt_ref"]["n_crowd"] == 4 and summ["student_static"]["n_crowd"] == 0
    st, gt = out / "student_static/train", out / "student_gt_ref/train"
    for p in sorted(gt.glob("*.png")):
        assert p.is_symlink() and p.resolve() == (st / p.name).resolve()
    a = np.asarray(Image.open(st / "000001_000000_k0.png"))
    assert a.shape == (H, W, 4)
    # Same seeds: the motion arm differs from the static arm only where a draw moves.
    ms = json.loads((out / "student_motion_aware/train" / ANN_FILE).read_text())["images"]
    ss = json.loads((st / ANN_FILE).read_text())["images"]
    for m, s in zip(ms, ss, strict=True):
        assert m["seed"] == s["seed"] and s["speed_mm_s"] == 0.0
        assert m["depth_noise_scale"] == s["depth_noise_scale"]
        am = np.asarray(Image.open(out / "student_motion_aware/train" / m["file_name"]))
        as_ = np.asarray(Image.open(st / s["file_name"]))
        assert np.array_equal(am[..., 3], as_[..., 3])  # identical height channel
        assert np.array_equal(am[..., :3], as_[..., :3]) == (m["speed_mm_s"] == 0.0)
    vimgs = json.loads((out / "valid" / ANN_FILE).read_text())["images"]
    assert [im["tag"] for im in vimgs] == ["clean", "m0", "clean", "m0"]
    assert all(im["speed_mm_s"] > 0 and not im["compensated"] for im in vimgs[1::2])


def test_split_writer_threaded_matches_serial_and_raises(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 255, (H, W, 4), dtype=np.uint8) for _ in range(5)]
    m = np.zeros((H, W), bool)
    m[2:9, 3:7] = True
    out = {}
    for workers in (0, 3):
        w = SplitWriter(tmp_path / f"w{workers}", workers=workers, max_pending=2)
        for i, im in enumerate(imgs):
            w.add(f"{i}.png", im, [m])
        out[workers] = w.close({})
        for i, im in enumerate(imgs):
            assert np.array_equal(np.asarray(Image.open(tmp_path / f"w{workers}" / f"{i}.png")), im)
    assert out[0]["annotations_sha256"] == out[3]["annotations_sha256"]
    assert sha256_file(tmp_path / "w0/3.png") == sha256_file(tmp_path / "w3/3.png")
    bad = SplitWriter(tmp_path / "bad", workers=2)
    bad.add("x.png", np.zeros((H, W, 5), np.uint8), [m])  # 5 channels: PIL cannot encode
    with pytest.raises((TypeError, ValueError, OSError)):
        bad.close({})
