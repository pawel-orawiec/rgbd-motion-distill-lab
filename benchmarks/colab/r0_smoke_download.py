"""R0 smoke test (Colab CPU runtime).

Checks T-LESS download throughput, the SHA-256 pin, image format and the GT support plane.

Run:
    colab --auth=adc --config /tmp/rgbd-motion-distill-lab.json run \
        benchmarks/colab/r0_smoke_download.py
Prints one JSON document between ===JSON=== markers.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import sys
import time
import urllib.request
import zipfile

import numpy as np
from PIL import Image

HF = "https://huggingface.co/datasets/bop-benchmark/tless/resolve"
REPO = f"{HF}/5fd309a04476a842d93abfb584fba9ee7caecdf1"
FILES = {
    "tless_base.zip": "dd70ca884b7c471a530a952f70c5ab2c212f3d2c2f371be86397442b97d70a7e",
    "tless_test_primesense_all.zip": (
        "ee2cbf634158cf940383247b45ab663cd6bd9dbe79e45f90eabd79aed5a04f9c"
    ),
}


def fetch(name: str, expected: str) -> dict[str, object]:
    t0 = time.perf_counter()
    h = hashlib.sha256()
    n = 0
    with urllib.request.urlopen(f"{REPO}/{name}") as r, open(f"/content/{name}", "wb") as f:
        while chunk := r.read(1 << 22):
            h.update(chunk)
            f.write(chunk)
            n += len(chunk)
    dt = time.perf_counter() - t0
    return {
        "file": name,
        "bytes": n,
        "seconds": round(dt, 2),
        "MBps": round(n / dt / 1e6, 1),
        "sha256": h.hexdigest(),
        "sha256_ok": h.hexdigest() == expected,
    }


def main() -> None:
    out: dict[str, object] = {"python": sys.version, "machine": platform.machine()}
    out["downloads"] = [fetch(k, v) for k, v in FILES.items()]
    z = zipfile.ZipFile("/content/tless_test_primesense_all.zip")
    checks = []
    for scene, im in [(1, 0), (9, 300), (20, 100)]:
        base = f"test_primesense/{scene:06d}"
        cam = json.loads(z.read(f"{base}/scene_camera.json"))[str(im)]
        gt = json.loads(z.read(f"{base}/scene_gt.json"))[str(im)]
        rgb = np.array(Image.open(io.BytesIO(z.read(f"{base}/rgb/{im:06d}.png"))))
        dimg = Image.open(io.BytesIO(z.read(f"{base}/depth/{im:06d}.png")))
        depth = np.array(dimg).astype(np.float64) * cam["depth_scale"]  # mm
        masks = [
            np.array(Image.open(io.BytesIO(z.read(f"{base}/mask_visib/{im:06d}_{i:06d}.png")))) > 0
            for i in range(len(gt))
        ]
        K = np.array(cam["cam_K"]).reshape(3, 3)
        R = np.array(cam["cam_R_w2c"]).reshape(3, 3)
        t = np.array(cam["cam_t_w2c"])
        hh, ww = depth.shape
        vv, uu = np.mgrid[0:hh, 0:ww]
        valid = depth > 0
        x = (uu - K[0, 2]) / K[0, 0] * depth
        y = (vv - K[1, 2]) / K[1, 1] * depth
        pc = np.stack([x, y, depth], -1)
        pw = (pc - t) @ R  # world coords: R^T (p - t)
        anyobj = np.any(masks, axis=0)
        bg = valid & ~anyobj
        zb = pw[..., 2][bg]
        # central background region near the objects (within 150 mm of world origin)
        near = bg & (np.linalg.norm(pw[..., :2], axis=-1) < 150)
        obj_z = [
            {
                "obj_id": o["obj_id"],
                "z_p02_mm": round(float(np.percentile(pw[..., 2][m & valid], 2)), 2),
                "z_p98_mm": round(float(np.percentile(pw[..., 2][m & valid], 98)), 2),
                "t_m2c_z_mm": round(o["cam_t_m2c"][2], 1),
                "median_depth_in_mask_mm": round(float(np.median(depth[m & valid])), 1),
                "px": int(m.sum()),
            }
            for o, m in zip(gt, masks, strict=True)
        ]
        checks.append(
            {
                "scene": scene,
                "im": im,
                "elev": cam.get("elev"),
                "rgb_shape": list(rgb.shape),
                "rgb_dtype": str(rgb.dtype),
                "depth_mode": dimg.mode,
                "depth_shape": list(depth.shape),
                "depth_valid_frac": round(float(valid.mean()), 4),
                "depth_mm_p01_p50_p99": [
                    round(float(v), 1) for v in np.percentile(depth[valid], [1, 50, 99])
                ],
                "bg_world_z_mm_p05_p50_p95_near": [
                    round(float(v), 2) for v in np.percentile(pw[..., 2][near], [5, 50, 95])
                ]
                if near.any()
                else None,
                "bg_world_z_mm_p05_p50_p95_all": [
                    round(float(v), 2) for v in np.percentile(zb, [5, 50, 95])
                ],
                "objects": obj_z,
            }
        )
    out["checks"] = checks
    print("===JSON===")
    print(json.dumps(out, indent=1))
    print("===JSON===")


if __name__ == "__main__":
    main()
