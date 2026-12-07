"""Gate R4 release audit: privacy scan of the tree and history, licence check of the lockfile.

Privacy: scans every tracked file and the full ``git log -p`` (plus author and committer
addresses) for e-mail addresses other than allowed no-reply forms, absolute home paths, private
key blocks and common token formats. The record stores only counts and locations, never the
matched text. Private names and terms are checked by a separate scanner whose term list is kept
outside this repository, so the list never enters it.

Licences: every package pinned in ``uv.lock`` that is installed in the current environment is
classified from its metadata (``License-Expression``, ``License`` and trove classifiers). Only
Apache-2.0, MIT, BSD, CC-BY and CC0 are accepted; anything else is listed for the owner.

Run: ``uv run python -m rgbd_lab.audit``; writes ``artifacts/r4/audit.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from importlib import metadata
from pathlib import Path
from typing import Any

import tomllib

ALLOWED_EMAIL = re.compile(
    r"(users\.noreply\.github\.com|noreply@anthropic\.com|@example\.(com|org))$"
)
EMAIL = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
PATTERNS = {
    "home_path": re.compile(r"/home/[a-z_][a-z0-9_-]*/|/Users/[A-Za-z0-9_-]+/"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "token": re.compile(
        r"\b(hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|ya29\.[A-Za-z0-9_-]{20,}"
        r"|sk-[A-Za-z0-9]{32,}|xox[baprs]-[A-Za-z0-9-]{10,})"
    ),
}
ALLOWED_LICENCES = (
    ("apache", "Apache"),
    ("mit", "MIT"),
    ("bsd", "BSD"),
    ("cc-by", "CC-BY"),
    ("cc0", "CC0"),
)
# History hits reviewed by hand: commit prefix -> what the matches are. Never personal data.
KNOWN_HISTORY_HITS = {
    "0c040fb3783a": "synthetic inputs of tests/test_audit.py (made-up address and home folders)",
    "c71dad8a1c86": "removal of the same synthetic inputs (the diff shows the deleted lines)",
}
COPYLEFT = re.compile(r"\b(a?gpl|lgpl)\b|general public", re.IGNORECASE)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def scan_text(text: str) -> Counter[str]:
    hits: Counter[str] = Counter()
    for m in EMAIL.finditer(text):
        if not ALLOWED_EMAIL.search(m.group(0)):
            hits["email"] += 1
    for name, pat in PATTERNS.items():
        hits[name] += len(pat.findall(text))
    return +hits


def scan_tree(repo: Path) -> dict[str, Any]:
    files = [f for f in _git(repo, "ls-files", "-z").split("\0") if f]
    found: dict[str, dict[str, int]] = {}
    for f in files:
        p = repo / f
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        hits = scan_text(text)
        if hits:
            found[f] = dict(sorted(hits.items()))
    return {"n_files": len(files), "files_with_hits": found}


def scan_history(repo: Path) -> dict[str, Any]:
    people = _git(repo, "log", "--all", "--format=%ae%n%ce").split()
    bad_addr = sorted({a for a in people if not ALLOWED_EMAIL.search(a)})
    by_commit: dict[str, dict[str, int]] = {}
    for sha in _git(repo, "rev-list", "--all").split():
        body = _git(repo, "show", "--format=%B", "--no-color", sha)
        hits = scan_text(body)
        if hits:
            by_commit[sha[:12]] = dict(sorted(hits.items()))
    return {
        "n_commits": len(set(_git(repo, "rev-list", "--all").split())),
        "n_disallowed_author_addresses": len(bad_addr),
        "commits_with_hits": by_commit,
        "known_hits": {c: KNOWN_HISTORY_HITS[c] for c in by_commit if c in KNOWN_HISTORY_HITS},
        "unexplained_hits": sorted(c for c in by_commit if c not in KNOWN_HISTORY_HITS),
    }


def classify_licence(meta: metadata.PackageMetadata) -> tuple[str, bool]:
    expr = meta.get("License-Expression") or ""
    lic = meta.get("License") or ""
    classifiers = [c for c in (meta.get_all("Classifier") or []) if c.startswith("License ::")]
    texts = [t for t in (expr, lic.splitlines()[0] if lic else "", *classifiers) if t]
    label = expr or (lic.splitlines()[0][:80] if lic else "") or "; ".join(classifiers) or "unknown"
    blob = " ".join(texts)
    if not blob or COPYLEFT.search(blob):
        return label, False
    low = blob.lower()
    ok = any(key in low for key, _ in ALLOWED_LICENCES)
    other = re.search(r"\b(mpl|psf|python software|isc|lgpl|unlicense|zlib|hpnd)\b", low)
    if expr:  # an SPDX expression: every term must be allowed (OR picks one; AND needs all)
        parts = re.split(r"\s+(?:OR|AND)\s+|[()]", expr)
        terms = [p.strip().lower() for p in parts if p.strip()]
        if " OR " in expr and " AND " not in expr:
            ok = any(any(k in t for k, _ in ALLOWED_LICENCES) for t in terms)
        else:
            ok = all(any(k in t for k, _ in ALLOWED_LICENCES) for t in terms)
        return label, ok
    return label, ok and other is None


def lock_packages(repo: Path) -> list[tuple[str, str]]:
    lock = tomllib.loads((repo / "uv.lock").read_text())
    root = lock.get("package", [])
    return sorted(
        (p["name"], p["version"])
        for p in root
        if "version" in p
        and p.get("source", {}).get("editable") is None
        and p.get("source", {}).get("virtual") is None
    )


def check_licences(repo: Path) -> dict[str, Any]:
    allowed: dict[str, str] = {}
    flagged: dict[str, str] = {}
    not_installed: list[str] = []
    for name, version in lock_packages(repo):
        try:
            meta = metadata.metadata(name)
        except metadata.PackageNotFoundError:
            not_installed.append(f"{name}=={version}")
            continue
        label, ok = classify_licence(meta)
        (allowed if ok else flagged)[f"{name}=={meta['Version']}"] = label
    return {
        "rule": "Apache-2.0, MIT, BSD, CC-BY, CC0 only; anything else is listed for the owner",
        "n_checked": len(allowed) + len(flagged),
        "allowed": dict(sorted(allowed.items())),
        "flagged": dict(sorted(flagged.items())),
        "not_installed_here": sorted(not_installed),
    }


def run_audit(repo: Path) -> dict[str, Any]:
    return {
        "schema": "rgbd-r4-audit/v1",
        "git_commit": _git(repo, "rev-parse", "HEAD").strip(),
        "privacy_tree": scan_tree(repo),
        "privacy_history": scan_history(repo),
        "licences": check_licences(repo),
        "repository_licence_apache_2_0": "Apache License" in (repo / "LICENSE").read_text()[:200]
        and "Version 2.0" in (repo / "LICENSE").read_text()[:300],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    rec = run_audit(repo)
    out = args.out or repo / "artifacts" / "r4" / "audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    tree, hist, lic = rec["privacy_tree"], rec["privacy_history"], rec["licences"]
    print(
        f"tree: {len(tree['files_with_hits'])} files with hits of {tree['n_files']}; "
        f"history: {len(hist['commits_with_hits'])} commits with hits "
        f"({len(hist['unexplained_hits'])} unexplained), "
        f"{hist['n_disallowed_author_addresses']} disallowed addresses; "
        f"licences: {lic['n_checked']} checked, {len(lic['flagged'])} flagged, "
        f"{len(lic['not_installed_here'])} not installed"
    )


if __name__ == "__main__":
    main()
