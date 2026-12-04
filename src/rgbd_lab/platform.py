"""Hardware-truth guards and runtime provenance.

Every measured artifact in this repository records the live platform it was produced on.
Only Google Colab GPUs are allowed for measurement; the workstation is CPU-only and the
platform flags reserved for other hardware (``rtx3090_server``, ``jetson_edge_verified``)
can never be emitted from this code base.
"""

from __future__ import annotations

import os
import platform as _py_platform
import subprocess
import sys
from collections.abc import Mapping
from typing import Any

# Platform flags this project may emit, keyed by (GPU name substring, compute capability).
ALLOWED_PLATFORMS: dict[str, tuple[str, tuple[int, int]]] = {
    "colab_l4_sm89": ("L4", (8, 9)),
    "colab_a100_sm80": ("A100", (8, 0)),
}
CPU_PLATFORM = "cpu_reference"
FORBIDDEN_PLATFORMS = frozenset({"rtx3090_server", "jetson_edge_verified"})

REQUIRED_PROVENANCE_KEYS = (
    "platform",
    "gpu_name",
    "driver",
    "cuda",
    "torch",
    "python",
    "git_commit",
)


class PlatformError(RuntimeError):
    """Raised when a run would produce a false or forbidden platform flag."""


def is_colab_vm(env: Mapping[str, str] | None = None) -> bool:
    """True on a Google Colab runtime (detected from the environment Colab sets)."""
    e = os.environ if env is None else env
    return any(k in e for k in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION"))


def classify_platform(gpu_name: str | None, capability: tuple[int, int] | None) -> str:
    """Map a live GPU name and compute capability to a platform flag.

    Returns ``cpu_reference`` when no GPU is used. Raises :class:`PlatformError` for any GPU
    that is not one of the Colab targets of this project (including the workstation RTX 3090).
    """
    if gpu_name is None:
        return CPU_PLATFORM
    for flag, (needle, cc) in ALLOWED_PLATFORMS.items():
        if needle in gpu_name and capability == cc:
            return flag
    raise PlatformError(
        f"GPU {gpu_name!r} (sm {capability}) is not an allowed measurement platform; "
        "this project measures only on Colab L4 (sm 8.9) or A100 (sm 8.0)."
    )


def validate_platform_flag(flag: str, *, on_colab: bool) -> None:
    """Reject forbidden flags and GPU flags that were not produced on a Colab VM."""
    if flag in FORBIDDEN_PLATFORMS:
        raise PlatformError(f"platform flag {flag!r} can never be produced by this project")
    if flag in ALLOWED_PLATFORMS and not on_colab:
        raise PlatformError(f"platform flag {flag!r} requires a live Colab VM")
    if flag not in ALLOWED_PLATFORMS and flag != CPU_PLATFORM:
        raise PlatformError(f"unknown platform flag {flag!r}")


def validate_provenance(prov: Mapping[str, Any]) -> None:
    """Check that an artifact's provenance block is complete and its platform flag legal."""
    missing = [k for k in REQUIRED_PROVENANCE_KEYS if k not in prov]
    if missing:
        raise PlatformError(f"provenance missing keys: {missing}")
    flag = str(prov["platform"])
    if flag in FORBIDDEN_PLATFORMS:
        raise PlatformError(f"platform flag {flag!r} can never be produced by this project")
    if flag in ALLOWED_PLATFORMS:
        needle, cc = ALLOWED_PLATFORMS[flag]
        if needle not in str(prov["gpu_name"]):
            raise PlatformError(f"platform {flag!r} inconsistent with gpu {prov['gpu_name']!r}")
        if tuple(prov.get("compute_capability", ())) != cc:
            raise PlatformError(f"platform {flag!r} requires compute capability {cc}")
        if not prov.get("colab_vm", False):
            raise PlatformError(f"platform {flag!r} must come from a Colab VM")
    elif flag != CPU_PLATFORM:
        raise PlatformError(f"unknown platform flag {flag!r}")


def assert_no_local_gpu() -> None:
    """Fail fast if a workstation process could see a CUDA device.

    Local work must run with ``CUDA_VISIBLE_DEVICES=""``; on Colab this check is skipped.
    """
    if is_colab_vm():
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        import torch

        if torch.cuda.is_available():
            raise PlatformError(
                "a CUDA device is visible on the workstation; run local commands with "
                'CUDA_VISIBLE_DEVICES="" (the local RTX 3090 is reserved for other work)'
            )


def _nvidia_smi_driver() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else None


def _git_commit(repo_dir: str | None) -> str:
    env_commit = os.environ.get("RGBD_GIT_COMMIT")
    if env_commit:
        return env_commit
    if repo_dir:
        marker = os.path.join(repo_dir, "GIT_COMMIT")
        if os.path.exists(marker):
            with open(marker, encoding="utf-8") as fh:
                return fh.read().strip()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=repo_dir,
            timeout=10,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def collect_provenance(*, use_gpu: bool, repo_dir: str | None = None) -> dict[str, Any]:
    """Collect live runtime provenance; on GPU runs this classifies the platform flag."""
    import torch

    prov: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "machine": _py_platform.machine(),
        "colab_vm": is_colab_vm(),
        "git_commit": _git_commit(repo_dir),
    }
    if use_gpu:
        if not torch.cuda.is_available():
            raise PlatformError("GPU run requested but no CUDA device is available")
        if not prov["colab_vm"]:
            raise PlatformError("GPU measurement is allowed only on a Colab VM")
        props = torch.cuda.get_device_properties(0)
        cc = (int(props.major), int(props.minor))
        prov.update(
            {
                "gpu_name": props.name,
                "compute_capability": list(cc),
                "gpu_total_memory_gib": round(props.total_memory / 2**30, 2),
                "driver": _nvidia_smi_driver(),
                "platform": classify_platform(props.name, cc),
            }
        )
    else:
        prov.update(
            {
                "gpu_name": None,
                "compute_capability": None,
                "driver": None,
                "platform": CPU_PLATFORM,
            }
        )
    validate_provenance(prov)
    return prov
