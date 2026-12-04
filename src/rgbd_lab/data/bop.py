"""Minimal reader for BOP-format RGB-D scenes (T-LESS ``test_primesense``) and PLY models."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    """SHA-256 of the canonical JSON encoding (sorted keys, no whitespace)."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=True).encode()
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class BopScene:
    """One BOP scene folder, e.g. ``<root>/test_primesense/000001``."""

    root: Path
    split_dir: str
    scene_id: int

    @property
    def path(self) -> Path:
        return self.root / self.split_dir / f"{self.scene_id:06d}"

    def rel(self, *parts: str) -> str:
        return "/".join([self.split_dir, f"{self.scene_id:06d}", *parts])

    @lru_cache(maxsize=4)  # noqa: B019 - scenes are few and immutable
    def _json(self, name: str) -> dict[str, Any]:
        with open(self.path / name, encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)
        return data

    def camera(self) -> dict[str, Any]:
        return self._json("scene_camera.json")

    def gt(self) -> dict[str, Any]:
        return self._json("scene_gt.json")

    def gt_info(self) -> dict[str, Any]:
        return self._json("scene_gt_info.json")

    def image_ids(self) -> list[int]:
        return sorted(int(k) for k in self.camera())

    def rgb_rel(self, im_id: int) -> str:
        return self.rel("rgb", f"{im_id:06d}.png")

    def depth_rel(self, im_id: int) -> str:
        return self.rel("depth", f"{im_id:06d}.png")

    def mask_visib_rel(self, im_id: int, gt_idx: int) -> str:
        return self.rel("mask_visib", f"{im_id:06d}_{gt_idx:06d}.png")


def load_rgb(root: str | Path, rel: str) -> NDArray[np.uint8]:
    return np.asarray(Image.open(Path(root) / rel).convert("RGB"))


def load_depth_mm(root: str | Path, rel: str, depth_scale: float) -> NDArray[np.float32]:
    """Depth PNG (uint16) scaled to millimetres; 0 marks invalid pixels."""
    raw = np.asarray(Image.open(Path(root) / rel), dtype=np.uint16)
    return (raw.astype(np.float32) * np.float32(depth_scale)).astype(np.float32)


def load_mask(root: str | Path, rel: str) -> NDArray[np.bool_]:
    return np.asarray(Image.open(Path(root) / rel)) > 0


def support_plane_from_pose(cam: dict[str, Any]) -> NDArray[np.float64]:
    """Support plane ``(n, d)`` in camera coords from the GT world pose (world z = 0 plane).

    Height above the support surface of a camera-frame point ``p`` is ``n . p + d`` (mm), with
    the normal pointing away from the table, towards the objects.
    """
    r = np.asarray(cam["cam_R_w2c"], dtype=np.float64).reshape(3, 3)
    t = np.asarray(cam["cam_t_w2c"], dtype=np.float64)
    n = r[:, 2]
    return np.array([n[0], n[1], n[2], -float(n @ t)])


def read_ply_mesh(path: str | Path) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Read vertices and triangle faces from a binary little-endian BOP PLY model."""
    with open(path, "rb") as fh:
        header: list[str] = []
        while True:
            line = fh.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        body = fh.read()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError("only binary little-endian PLY is supported")
    n_vert = n_face = 0
    vprops: list[str] = []
    current = ""
    for line in header:
        tok = line.split()
        if tok[:1] == ["element"]:
            current = tok[1]
            if current == "vertex":
                n_vert = int(tok[2])
            elif current == "face":
                n_face = int(tok[2])
        elif tok[:1] == ["property"] and current == "vertex":
            if tok[1] != "float":
                raise ValueError("only float vertex properties are supported")
            vprops.append(tok[2])
    stride = 4 * len(vprops)
    verts_all = np.frombuffer(body[: n_vert * stride], dtype="<f4").reshape(n_vert, len(vprops))
    xyz = verts_all[:, [vprops.index(c) for c in ("x", "y", "z")]].astype(np.float32)
    rec = np.dtype([("n", "u1"), ("idx", "<i4", (3,))])
    faces_raw = np.frombuffer(body[n_vert * stride : n_vert * stride + n_face * rec.itemsize], rec)
    if not np.all(faces_raw["n"] == 3):
        raise ValueError("only triangle faces are supported")
    return xyz, faces_raw["idx"].astype(np.int64)


def sample_mesh_surface(
    verts: NDArray[np.float32], faces: NDArray[np.int64], n: int, seed: int = 0
) -> NDArray[np.float64]:
    """Area-weighted uniform surface samples (``n x 3``) of a triangle mesh."""
    rng = np.random.default_rng(seed)
    a, b, c = (verts[faces[:, i]].astype(np.float64) for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(faces), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w0, w1, w2 = 1 - s, s * (1 - r2), s * r2
    out: NDArray[np.float64] = w0[:, None] * a[idx] + w1[:, None] * b[idx] + w2[:, None] * c[idx]
    return out


def render_points_zbuffer(
    points_cam: NDArray[np.float64], k: NDArray[np.float64], shape: tuple[int, int]
) -> NDArray[np.float64]:
    """Nearest-pixel z-buffer of camera-frame points (0 where nothing projects)."""
    h, w = shape
    z = points_cam[:, 2]
    ok = z > 0
    u = np.rint(k[0, 0] * points_cam[ok, 0] / z[ok] + k[0, 2]).astype(np.int64)
    v = np.rint(k[1, 1] * points_cam[ok, 1] / z[ok] + k[1, 2]).astype(np.int64)
    zz = z[ok]
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    flat = v[inb] * w + u[inb]
    zbuf = np.full(h * w, np.inf)
    np.minimum.at(zbuf, flat, zz[inb])
    zbuf[~np.isfinite(zbuf)] = 0.0
    return zbuf.reshape(h, w)
