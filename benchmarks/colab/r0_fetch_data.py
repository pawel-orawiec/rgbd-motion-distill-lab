"""Fetch and extract the pinned T-LESS archives on a Colab VM (SHA-256 verified).

Usage (on the VM, repository bundle installed): ``python benchmarks/colab/r0_fetch_data.py``
Writes the extracted tree to ``/content/data/tless`` and a JSON log to ``/content/out``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from rgbd_lab.data.tless import ARCHIVES, download, extract


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/data/tless")
    ap.add_argument("--dl", default="/content/dl")
    ap.add_argument("--out", default="/content/out")
    ap.add_argument("--keep-archives", action="store_true")
    ap.add_argument(
        "--scenes",
        default="",
        help="comma-separated scene ids to extract from the test archive (default: all)",
    )
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    downloads: list[dict[str, Any]] = []
    extracted: dict[str, int] = {}
    t0 = time.perf_counter()
    for name in ARCHIVES:
        downloads.append(download(name, args.dl))
        print("downloaded", downloads[-1], flush=True)
        prefixes: tuple[str, ...] = ()
        if args.scenes and name == "tless_test_primesense_all.zip":
            prefixes = tuple(f"test_primesense/{int(x):06d}/" for x in args.scenes.split(","))
        extracted[name] = extract(Path(args.dl) / name, args.root, prefixes)
        print("extracted", name, extracted[name], flush=True)
        if not args.keep_archives:
            os.remove(Path(args.dl) / name)
    log = {
        "downloads": downloads,
        "extracted": extracted,
        "total_seconds": round(time.perf_counter() - t0, 1),
    }
    with open(Path(args.out) / "fetch_log.json", "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=1)
    print("FETCH_DONE", json.dumps(log), flush=True)


if __name__ == "__main__":
    main()
