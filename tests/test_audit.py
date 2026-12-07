"""CPU tests of the R4 release audit (privacy patterns and licence classification)."""

from __future__ import annotations

import subprocess
from email.message import Message
from pathlib import Path
from typing import Any, cast

from rgbd_lab.audit import classify_licence, scan_history, scan_text, scan_tree


def _meta(**fields: str | list[str]) -> Any:
    m = Message()
    for k, val in fields.items():
        for item in val if isinstance(val, list) else [val]:
            m[k.replace("_", "-")] = item
    return cast(Any, m)


def test_scan_text_finds_private_patterns_and_skips_allowed() -> None:
    # Synthetic inputs are assembled at run time, so this file itself scans clean.
    fake_token = "hf_" + "a" * 34
    fake_mail = "jane.doe" + "@" + "mail.invalid"
    home, mac = "/" + "home/alice/data", "/" + "Users/bob/x"
    text = (
        "Co-Authored-By: Bot <noreply@anthropic.com>\n"
        "author 1+someone@users.noreply.github.com\n"
        "@pytest.fixture\n"
        "+@triton.jit\n"
        f"contact {fake_mail}\n"
        f"path {home} and {mac}\n"
        f"token {fake_token}\n"
    )
    hits = scan_text(text)
    assert hits == {"email": 1, "home_path": 2, "token": 1}


def test_classify_licence_rules() -> None:
    assert classify_licence(_meta(License_Expression="MIT"))[1]
    assert classify_licence(_meta(License_Expression="Apache-2.0 OR GPL-2.0-only"))[1] is False
    assert classify_licence(_meta(License_Expression="BSD-3-Clause AND Zlib"))[1] is False
    assert classify_licence(_meta(License_Expression="MIT OR Apache-2.0"))[1]
    assert classify_licence(_meta(License_Expression="PSF-2.0"))[1] is False
    assert classify_licence(_meta(Classifier=["License :: OSI Approved :: BSD License"]))[1]
    mpl = "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)"
    assert classify_licence(_meta(Classifier=[mpl]))[1] is False
    assert classify_licence(_meta(License="GNU General Public License v3"))[1] is False
    assert classify_licence(_meta())[1] is False  # unknown is never accepted


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_tree_and_history_scan(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "1+x@users.noreply.github.com")
    _git(tmp_path, "config", "user.name", "x")
    (tmp_path / "a.md").write_text("see /" + "home/carol/notes\n")
    _git(tmp_path, "add", "a.md")
    _git(tmp_path, "commit", "-q", "-m", "add")
    (tmp_path / "a.md").write_text("clean\n")
    _git(tmp_path, "commit", "-q", "-am", "clean")
    tree = scan_tree(tmp_path)
    assert tree["files_with_hits"] == {}
    hist = scan_history(tmp_path)
    assert hist["n_commits"] == 2
    assert hist["n_disallowed_author_addresses"] == 0
    assert sum(h.get("home_path", 0) for h in hist["commits_with_hits"].values()) == 2
    assert len(hist["unexplained_hits"]) == 2 and hist["known_hits"] == {}  # add + removal diff
