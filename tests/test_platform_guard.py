"""Hardware-truth guards: no fake platform flags, no local GPU, complete provenance."""

from __future__ import annotations

import os

import pytest

from rgbd_lab.platform import (
    CPU_PLATFORM,
    PlatformError,
    assert_no_local_gpu,
    classify_platform,
    collect_provenance,
    is_colab_vm,
    validate_platform_flag,
    validate_provenance,
)


def _prov(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "platform": "colab_l4_sm89",
        "gpu_name": "NVIDIA L4",
        "compute_capability": [8, 9],
        "colab_vm": True,
        "driver": "580.82.07",
        "cuda": "13.0",
        "torch": "2.14.1",
        "python": "3.13.18",
        "git_commit": "abc",
    }
    base.update(kw)
    return base


def test_classify_allowed_colab_gpus() -> None:
    assert classify_platform("NVIDIA L4", (8, 9)) == "colab_l4_sm89"
    assert classify_platform("NVIDIA A100-SXM4-40GB", (8, 0)) == "colab_a100_sm80"
    assert classify_platform(None, None) == CPU_PLATFORM


@pytest.mark.parametrize(
    "name,cc",
    [("NVIDIA GeForce RTX 3090", (8, 6)), ("Orin", (8, 7)), ("NVIDIA L4", (8, 6)), ("T4", (7, 5))],
)
def test_classify_rejects_other_gpus(name: str, cc: tuple[int, int]) -> None:
    with pytest.raises(PlatformError):
        classify_platform(name, cc)


@pytest.mark.parametrize("flag", ["rtx3090_server", "jetson_edge_verified", "made_up"])
def test_forbidden_or_unknown_flags(flag: str) -> None:
    with pytest.raises(PlatformError):
        validate_platform_flag(flag, on_colab=True)
    with pytest.raises(PlatformError):
        validate_provenance(_prov(platform=flag))


def test_colab_flag_requires_colab_vm() -> None:
    validate_platform_flag("colab_l4_sm89", on_colab=True)
    with pytest.raises(PlatformError):
        validate_platform_flag("colab_l4_sm89", on_colab=False)
    with pytest.raises(PlatformError):
        validate_provenance(_prov(colab_vm=False))


def test_provenance_consistency() -> None:
    validate_provenance(_prov())
    with pytest.raises(PlatformError):
        validate_provenance(_prov(gpu_name="NVIDIA A100"))
    with pytest.raises(PlatformError):
        validate_provenance(_prov(compute_capability=[8, 6]))
    p = _prov()
    del p["git_commit"]
    with pytest.raises(PlatformError):
        validate_provenance(p)


def test_colab_detection() -> None:
    assert is_colab_vm({"COLAB_RELEASE_TAG": "release-colab"})
    assert not is_colab_vm({})


def test_local_test_session_is_cpu_only() -> None:
    """The workstation test run must not see the local RTX 3090."""
    if is_colab_vm():
        pytest.skip("on Colab")
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert_no_local_gpu()
    prov = collect_provenance(use_gpu=False)
    assert prov["platform"] == CPU_PLATFORM
    with pytest.raises(PlatformError):
        collect_provenance(use_gpu=True)
