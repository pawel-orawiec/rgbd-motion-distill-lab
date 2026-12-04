"""Pinned T-LESS (BOP) source: Hugging Face revision, archive SHA-256s and licence."""

from __future__ import annotations

import hashlib
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

HF_REPO = "bop-benchmark/tless"
HF_REVISION = "5fd309a04476a842d93abfb584fba9ee7caecdf1"
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"

ARCHIVES: dict[str, dict[str, Any]] = {
    "tless_base.zip": {
        "sha256": "dd70ca884b7c471a530a952f70c5ab2c212f3d2c2f371be86397442b97d70a7e",
        "bytes": 49597,
    },
    "tless_models.zip": {
        "sha256": "6a29c59766b8d2af05e62e71739f0ca7243ad81bc3c7f9a24925504a8cb37928",
        "bytes": 33468762,
    },
    "tless_test_primesense_all.zip": {
        "sha256": "ee2cbf634158cf940383247b45ab663cd6bd9dbe79e45f90eabd79aed5a04f9c",
        "bytes": 8330530161,
    },
}

DATASET_META: dict[str, Any] = {
    "name": "T-LESS (BOP format), real test scenes, Primesense Carmine 1.09 RGB-D",
    "citation": "Hodan et al., T-LESS: An RGB-D Dataset for 6D Pose Estimation of "
    "Texture-less Objects, WACV 2017",
    "licence": "CC-BY-4.0",
    "licence_sources": [
        "https://bop.felk.cvut.cz/datasets/ (T-LESS: license CC BY 4.0)",
        f"https://huggingface.co/datasets/{HF_REPO} (card: license cc-by-4.0)",
    ],
    "hf_repo": HF_REPO,
    "hf_revision": HF_REVISION,
    "archive": "tless_test_primesense_all.zip",
    "archive_sha256": ARCHIVES["tless_test_primesense_all.zip"]["sha256"],
    "split_dir": "test_primesense",
    "scene_ids": list(range(1, 21)),
    "image_size_wh": [720, 540],
    "depth_unit": "uint16 x depth_scale (0.1) = mm",
}


def download(name: str, dest_dir: str | Path) -> dict[str, Any]:
    """Stream one pinned archive to ``dest_dir`` verifying its SHA-256 on the fly."""
    dest = Path(dest_dir) / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    n = 0
    t0 = time.perf_counter()
    with urllib.request.urlopen(f"{HF_BASE}/{name}") as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 22):
            h.update(chunk)
            f.write(chunk)
            n += len(chunk)
    dt = time.perf_counter() - t0
    digest = h.hexdigest()
    if digest != ARCHIVES[name]["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {name}: {digest}")
    return {"file": name, "bytes": n, "seconds": round(dt, 1), "MBps": round(n / dt / 1e6, 1)}


def extract(archive: str | Path, dest_dir: str | Path, prefixes: tuple[str, ...] = ()) -> int:
    """Extract members (optionally only those under ``prefixes``); returns member count."""
    count = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if prefixes and not info.filename.startswith(prefixes):
                continue
            z.extract(info, dest_dir)
            count += 1
    return count
