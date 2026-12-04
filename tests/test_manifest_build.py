"""Lockfile builder / validator on a synthetic BOP tree (no real data needed)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from rgbd_lab.data.bop import read_ply_mesh, render_points_zbuffer, sample_mesh_surface
from rgbd_lab.data.manifest import LockfileError, build_lockfile, validate_lockfile
from rgbd_lab.data.regimes import tag_objects
from rgbd_lab.data.splits import SplitRule, assign_splits, scene_families, select_frames

H, W = 48, 64
K = [200.0, 0.0, 32.0, 0.0, 200.0, 24.0, 0.0, 0.0, 1.0]  # 3 mm pixels at 600 mm
K_FINE = [400.0, 0.0, 32.0, 0.0, 400.0, 24.0, 0.0, 0.0, 1.0]  # 1.5 mm pixels
ELEVS = [15, 25, 35, 45, 55, 65, 75]
# scene id -> object ids (families: 3 & 4 identical; strata low/mid/high)
SCENES = {
    1: [1, 2, 3],
    2: [4, 5, 6, 7],
    3: [1, 2, 8, 9, 10, 11],
    4: [11, 10, 9, 8, 2, 1],
    5: [5, 6, 7, 8, 9, 12, 13, 14],
    6: [1, 3, 5],
    7: [2, 4, 6, 8, 10, 12, 14, 15, 16],
    8: [7, 7, 8, 8, 9, 9],
    9: [3, 3, 3, 3, 3],
    10: [9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
}


def _write_scene(root: Path, sid: int, objs: list[int]) -> None:
    d = root / "test_primesense" / f"{sid:06d}"
    for sub in ("rgb", "depth", "mask_visib"):
        (d / sub).mkdir(parents=True)
    cams, gts, infos = {}, {}, {}
    for im in range(len(ELEVS) * 2):
        depth = np.full((H, W), 600.0)
        masks = []
        for i, _ in enumerate(objs[:6]):
            m = np.zeros((H, W), dtype=bool)
            r, c = 4 + (i // 3) * 22, 3 + (i % 3) * 20
            m[r : r + 14, c : c + 14 if i != 1 else c + 20] = True  # obj 1 touches obj 2
            masks.append(m)
            depth[m] = 600.0 - (8.0 if i == 2 else 40.0)  # obj index 2 is thin
        for _ in range(len(objs[:6]), len(objs)):
            masks.append(np.zeros((H, W), dtype=bool))
        Image.fromarray(np.zeros((H, W, 3), np.uint8) + im).save(d / "rgb" / f"{im:06d}.png")
        Image.fromarray((depth * 10).astype(np.uint16)).save(d / "depth" / f"{im:06d}.png")
        for i, m in enumerate(masks):
            Image.fromarray(m.astype(np.uint8) * 255).save(
                d / "mask_visib" / f"{im:06d}_{i:06d}.png"
            )
        cams[str(im)] = {
            "cam_K": K,
            "depth_scale": 0.1,
            "elev": ELEVS[im % len(ELEVS)],
            "cam_R_w2c": [1, 0, 0, 0, -1, 0, 0, 0, -1],
            "cam_t_w2c": [0, 0, 600.0],
        }
        gts[str(im)] = [{"obj_id": o, "cam_t_m2c": [0.0, 0.0, 580.0]} for o in objs]
        infos[str(im)] = [
            {"visib_fract": 0.9 if m.any() else 0.0, "px_count_visib": int(m.sum())} for m in masks
        ]
    for name, obj in (("scene_camera", cams), ("scene_gt", gts), ("scene_gt_info", infos)):
        (d / f"{name}.json").write_text(json.dumps(obj))


@pytest.fixture(scope="module")
def lock(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("bop")
    for sid, objs in SCENES.items():
        _write_scene(root, sid, objs)
    rule = SplitRule(test_per_stratum=1, val_per_stratum=1)
    return build_lockfile(root, sorted(SCENES), dataset_meta={"name": "synthetic"}, rule=rule)


def test_families_and_assignment_rule() -> None:
    fams = scene_families(SCENES)
    assert [3, 4] in fams
    a = assign_splits(SCENES, SplitRule(test_per_stratum=1, val_per_stratum=1))
    assert a == assign_splits(SCENES, SplitRule(test_per_stratum=1, val_per_stratum=1))
    flat = [s for v in a.values() for s in v]
    assert sorted(flat) == sorted(SCENES)
    home = {s: k for k, v in a.items() for s in v}
    assert home[3] == home[4]


def test_frame_selection() -> None:
    elev = {i: ELEVS[i % 7] for i in range(14)}
    assert select_frames(elev, "train_distill") == list(range(14))
    sel = select_frames(elev, "test_eval")
    assert all(elev[i] in (55, 65, 75) for i in sel) and len(sel) == 3  # stride 2 of 2 views


def test_built_lockfile_validates_and_tags_regimes(lock: dict[str, Any]) -> None:
    validate_lockfile(lock)
    test_frames = lock["splits"]["test_eval"]["frames"]
    objs = test_frames[0]["objects"]
    regimes = [o["regime"] for o in objs if o["valid"]]
    assert "thin_or_low_height" in regimes and "cluttered_touching" in regimes
    assert "isolated" in regimes
    assert all(o["valid"] is False for o in objs if o["px_visib"] == 0)
    iso = next(o for o in objs if o["regime"] == "isolated")
    assert abs(iso["height_mm"] - 40.0) < 1e-3
    assert abs(test_frames[0]["plane_bg_residual_mm"]["median"]) < 1e-6


@pytest.mark.parametrize("attack", ["leak", "dup", "hash", "family", "elev", "summary"])
def test_validator_rejects_tampering(lock: dict[str, Any], attack: str) -> None:
    bad = copy.deepcopy(lock)
    sp = bad["splits"]
    if attack == "leak":
        sp["val_tune"]["scenes"].append(sp["test_eval"]["scenes"][0])
    elif attack == "dup":
        sp["test_eval"]["frames"].append(copy.deepcopy(sp["test_eval"]["frames"][0]))
    elif attack == "hash":
        sp["test_eval"]["frames"][0]["rgb_sha256"] = "0" * 64
    elif attack == "family":
        bad["scene_families"].append([sp["test_eval"]["scenes"][0], sp["val_tune"]["scenes"][0]])
    elif attack == "elev":
        sp["test_eval"]["frames"][0]["elev"] = 15
    elif attack == "summary":
        bad["summary"]["test_eval"]["frames"] += 1
    if attack not in ("family", "summary"):
        from rgbd_lab.data.bop import sha256_json

        if attack == "hash":
            pass  # content hash must catch the edit
        else:
            bad["content_sha256"] = sha256_json(bad["splits"])
    with pytest.raises(LockfileError):
        validate_lockfile(bad)


def test_regime_gap_rule_without_2d_contact() -> None:
    depth = np.full((H, W), 600.0)
    k = np.asarray(K_FINE).reshape(3, 3)
    a = np.zeros((H, W), bool)
    b = np.zeros((H, W), bool)
    a[10:30, 5:20] = True
    b[10:30, 24:40] = True  # 4 px apart: ~6 mm at 600 mm -> touching by the 3D gap rule
    depth[a | b] = 560.0
    plane = np.array([0.0, 0.0, -1.0, 600.0])
    tags = tag_objects([a, b], depth, k, plane)
    assert not tags[0]["contact_2d"] and tags[0]["touching"]
    assert tags[0]["min_gap_mm"] < 10.0


def test_ply_reader_and_zbuffer(tmp_path: Path) -> None:
    verts = np.array([[-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0]], dtype="<f4")
    faces = [(0, 1, 2), (0, 2, 3)]
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty float x\n"
        "property float y\nproperty float z\nelement face 2\n"
        "property list uchar int vertex_indices\nend_header\n"
    )
    body = verts.tobytes() + b"".join(
        np.uint8(3).tobytes() + np.asarray(f, "<i4").tobytes() for f in faces
    )
    p = tmp_path / "sq.ply"
    p.write_bytes(header.encode() + body)
    v, f = read_ply_mesh(p)
    assert v.shape == (4, 3) and f.tolist() == [[0, 1, 2], [0, 2, 3]]
    pts = sample_mesh_surface(v, f, 20000) + np.array([0.0, 0.0, 500.0])
    assert np.all(np.abs(pts[:, :2]) <= 10.0 + 1e-6)
    k = np.asarray(K_FINE).reshape(3, 3)
    zb = render_points_zbuffer(pts, k, (H, W))
    assert np.allclose(zb[zb > 0], 500.0) and (zb > 0).sum() > 100
