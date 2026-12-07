"""CPU tests of the R4 fresh-clone recorder (parsing and guards only; no clone is made)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rgbd_lab.fresh_clone import pytest_counts, run_check


def test_pytest_counts_reads_the_final_summary_line() -> None:
    out = "....s..\n156 passed, 1 skipped in 9.12s\n"
    assert pytest_counts(out) == {"passed": 156, "skipped": 1}
    out = "F.\n=== 1 failed, 3 passed, 2 errors in 1.0s ===\n"
    assert pytest_counts(out) == {"failed": 1, "passed": 3, "error": 2}
    assert pytest_counts("no tests ran in 0.01s\n") == {}


def test_existing_workdir_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        run_check(tmp_path, tmp_path)
