"""Gate R4 fresh-clone check (spec R4 §3), CPU only.

Clones the committed ``HEAD`` of this repository into an empty directory, then runs, inside the
clone: ``uv sync``, the four CPU quality gates with ``CUDA_VISIBLE_DEVICES=""``, the report
generator, and ``git diff --exit-code`` on the generated summary and report. Uncommitted changes
in the working copy are not part of the check. The record (``artifacts/r4/fresh_clone.json``)
holds the tested commit, tool versions, each command's exit code and the test count.

Committing the record moves ``HEAD`` by one commit that adds only the record itself.

Run: ``uv run python -m rgbd_lab.fresh_clone --workdir DIR`` (DIR must not exist yet).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

STEPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("uv_sync", ("uv", "sync")),
    ("ruff_format", ("uv", "run", "ruff", "format", "--check", ".")),
    ("ruff_check", ("uv", "run", "ruff", "check", ".")),
    ("mypy", ("uv", "run", "mypy")),
    ("pytest", ("uv", "run", "pytest", "-q")),
    ("report_generator", ("uv", "run", "python", "-m", "rgbd_lab.report", "--no-svg")),
    (
        "generated_unchanged",
        (
            "git",
            "diff",
            "--exit-code",
            "--stat",
            "artifacts/summary/summary.json",
            "artifacts/summary/report.md",
            "artifacts/summary/figures",
        ),
    ),
)
PYTEST_COUNTS = re.compile(r"(\d+) (passed|failed|skipped|errors?)")


def pytest_counts(output: str) -> dict[str, int]:
    """Counts from pytest's final summary line, e.g. ``156 passed, 1 skipped in 9.1s``."""
    lines = [ln for ln in output.splitlines() if re.search(r"\b(passed|failed)\b", ln)]
    if not lines:
        return {}
    return {
        k.rstrip("s") if k.startswith("error") else k: int(n)
        for n, k in PYTEST_COUNTS.findall(lines[-1])
    }


def _run(cmd: tuple[str, ...], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), cwd=cwd, env=env, capture_output=True, text=True)


def _version(cmd: tuple[str, ...], cwd: Path, env: dict[str, str]) -> str:
    out = _run(cmd, cwd, env)
    return (out.stdout or out.stderr).strip().splitlines()[0] if out.returncode == 0 else "?"


def run_check(repo: Path, workdir: Path) -> dict[str, Any]:
    if workdir.exists():
        raise FileExistsError(f"{workdir} must not exist")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    env.pop("VIRTUAL_ENV", None)  # the clone gets its own environment
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    subprocess.run(
        ["git", "clone", "--quiet", "--no-hardlinks", str(repo), str(workdir)],
        check=True,
        capture_output=True,
    )
    steps: dict[str, Any] = {}
    for name, cmd in STEPS:
        out = _run(cmd, workdir, env)
        rec: dict[str, Any] = {"command": " ".join(cmd), "exit_code": out.returncode}
        if name == "pytest":
            rec["counts"] = pytest_counts(out.stdout)
        if out.returncode != 0:
            rec["tail"] = (out.stdout + out.stderr).strip().splitlines()[-15:]
        steps[name] = rec
        if name == "uv_sync" and out.returncode != 0:
            break
    clone_head = _run(("git", "rev-parse", "HEAD"), workdir, env).stdout.strip()
    return {
        "schema": "rgbd-r4-fresh-clone/v1",
        "git_commit": head,
        "clone_commit_matches": clone_head == head,
        "platform": "cpu_workstation",
        "cuda_visible_devices": "",
        "python": _version(("uv", "run", "python", "--version"), workdir, env),
        "uv": _version(("uv", "--version"), workdir, env),
        "os": f"{platform.system()} {platform.machine()}",
        "steps": steps,
        "passes": clone_head == head
        and all(s["exit_code"] == 0 for s in steps.values())
        and len(steps) == len(STEPS),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", type=Path, required=True)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    rec = run_check(repo, args.workdir.resolve())
    out = repo / "artifacts" / "r4" / "fresh_clone.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    tests = rec["steps"].get("pytest", {}).get("counts", {})
    print(f"wrote {out.relative_to(repo)}: passes={rec['passes']} tests={tests}")


if __name__ == "__main__":
    main()
