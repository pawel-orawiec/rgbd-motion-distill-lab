"""Integrity of the committed frozen lockfile (zero leakage, pinned hashes, minimum sizes)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rgbd_lab.data.bop import sha256_file
from rgbd_lab.data.manifest import validate_lockfile
from rgbd_lab.data.splits import SPLITS, SplitRule
from rgbd_lab.data.tless import DATASET_META, HF_REVISION

FROZEN = Path(__file__).resolve().parents[1] / "benchmarks" / "frozen"
LOCK = FROZEN / "rgbd-eval-v1.lock.json"
CHECKSUM = FROZEN / "rgbd-eval-v1.lock.json.sha256"


@pytest.fixture(scope="module")
def lock() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(LOCK.read_text(encoding="utf-8"))
    return data


def test_file_checksum_pinned() -> None:
    expected = CHECKSUM.read_text(encoding="utf-8").split()[0]
    assert sha256_file(LOCK) == expected


def test_validator_passes(lock: dict[str, Any]) -> None:
    validate_lockfile(lock)


def test_scene_disjoint_and_complete(lock: dict[str, Any]) -> None:
    sets = [set(lock["splits"][s]["scenes"]) for s in SPLITS]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert not sets[i] & sets[j]
    assert set().union(*sets) == set(DATASET_META["scene_ids"])
    for s in SPLITS:
        frame_scenes = {f["scene"] for f in lock["splits"][s]["frames"]}
        assert frame_scenes == set(lock["splits"][s]["scenes"])


def test_no_shared_frame_files(lock: dict[str, Any]) -> None:
    seen: dict[str, str] = {}
    for s in SPLITS:
        for f in lock["splits"][s]["frames"]:
            for key in ("rgb", "depth"):
                assert seen.setdefault(f[key], s) == s


def test_families_not_split(lock: dict[str, Any]) -> None:
    where = {sc: s for s in SPLITS for sc in lock["splits"][s]["scenes"]}
    for fam in lock["scene_families"]:
        assert len({where[sc] for sc in fam}) == 1


def test_pinned_dataset_and_rule(lock: dict[str, Any]) -> None:
    assert lock["dataset"]["hf_revision"] == HF_REVISION
    assert lock["dataset"]["licence"] == "CC-BY-4.0"
    assert lock["split_rule"]["seed"] == SplitRule().seed
    assert lock["splits"]["test_eval"]["scenes"] == [4, 6, 7, 8, 10, 12, 19]
    assert lock["splits"]["val_tune"]["scenes"] == [2, 9, 15]


def test_test_eval_minimum_size(lock: dict[str, Any]) -> None:
    summ = lock["summary"]["test_eval"]
    assert summ["frames"] >= 400
    assert summ["instances_valid"] >= 1500
