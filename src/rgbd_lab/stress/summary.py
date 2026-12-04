"""Gate R1 summary tables, generated from committed JSON evidence in ``artifacts/r1/``.

Reads ``stress_<method>.json``, ``stress_timing.json`` and ``edge_<candidate>.json``; writes
``artifacts/r1/r1_summary.json`` (with a SHA-256 pointer to every source) and
``artifacts/summary/r1_stress.md``. Run: ``uv run python -m rgbd_lab.stress.summary``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rgbd_lab.data.bop import sha256_file

STRESS_ORDER = ("depth_geometric", "sam2_depth_prompted", "oracle_sam2_gt_box_prompted")
MODE_ORDER = ("none", "frame", "per_row", "oracle_per_row")
TIMING_SEGMENTS = ("unwarp_per_row", "unwarp_frame", "sam2_encoder", "sam2_decode_depth_prompts")


def _f(x: Any, nd: int = 2) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _load(paths: list[Path], key: str) -> dict[str, tuple[Path, dict[str, Any]]]:
    out = {}
    for p in paths:
        rec = json.loads(p.read_text())
        out[rec[key]] = (p, rec)
    return out


def _cell_sort(cell: str) -> tuple[int, float]:
    v, t = cell.split("_")
    return int(v[1:]), float(t[1:])


def _centroid(block: dict[str, Any]) -> dict[str, Any]:
    ucb = (block.get("p95_bootstrap") or {}).get("ucb95")
    return {
        "n": block.get("n", 0),
        "p50_mm": block.get("p50_mm"),
        "p95_mm": block.get("p95_mm"),
        "p95_ucb95_mm": ucb,
        "max_mm": block.get("max_mm"),
        "frac_le_3mm": block.get("frac_le_3mm"),
    }


def _mode_row(block: dict[str, Any]) -> dict[str, Any]:
    gt = block["vs_gt"]
    return {
        "f1_at_50": gt["f1_at_50"]["overall"].get("f1"),
        "f1_at_75": gt["f1_at_75"]["overall"].get("f1"),
        "centroid_vs_gt": _centroid(gt["centroid_3d"]["overall"]),
        "motion_only": _centroid(block["motion_only"]["overall"]),
        "motion_only_by_regime": {
            g: _centroid(v)
            for g, v in block["motion_only"].items()
            if g in ("isolated", "cluttered_touching")
        },
    }


def _method_block(rec: dict[str, Any]) -> dict[str, Any]:
    st = rec["static"]
    cells = {}
    for cell in sorted(rec.get("cells", {}), key=_cell_sort):
        modes = rec["cells"][cell]
        cells[cell] = {m: _mode_row(modes[m]) for m in MODE_ORDER if m in modes}
    comps = {}
    for cell, per in rec.get("comparisons", {}).items():
        comps[cell] = {
            name: {
                ref: {
                    "n_paired": c["n_paired"],
                    "p95_diff_mm": c["p95_diff_mm"],
                    "mean_diff_mm": c["mean_diff_mm"],
                }
                for ref, c in by_ref.items()
            }
            for name, by_ref in per.items()
        }
    return {
        "n_frames": rec.get("n_frames", st.get("n_frames")),
        "uses_gt_at_inference": rec.get("uses_gt_at_inference"),
        "motion_immune": bool(rec.get("motion_immune", False)),
        "note": rec.get("note"),
        "static": {
            "f1_at_50": st["f1_at_50"]["overall"].get("f1"),
            "f1_at_75": st["f1_at_75"]["overall"].get("f1"),
            "map_50_95": st.get("map_50_95"),
            "centroid_vs_gt": _centroid(st["centroid_3d"]["overall"]),
        },
        "cells": cells,
        "comparisons": comps,
        "h1": rec.get("h1"),
    }


def _sampling_block(rec: dict[str, Any]) -> dict[str, Any]:
    """Warp-sampling sensitivity check (``val_tune``; selects nothing)."""
    cells: dict[str, Any] = {}
    for cell, c in rec["cells"].items():
        cells[cell] = {
            "variants": {
                v: {
                    "f1_at_50": x["f1_at_50"]["overall"]["f1"],
                    "centroid_vs_gt": _centroid(x["centroid_vs_gt"]["overall"]),
                    "motion_only": _centroid(x["motion_only"]["overall"]),
                }
                for v, x in c["variants"].items()
            },
            "nearest_minus_bilinear_p95_mm": {
                ref: c["nearest_minus_bilinear"][ref]["p95_diff_mm"] for ref in ("motion", "gt")
            },
            "n_paired": c["nearest_minus_bilinear"]["motion"]["n_paired"],
        }
    return {
        "split": rec["split"],
        "n_frames": rec["n_frames"],
        "platform": rec["provenance"]["platform"],
        "cells": cells,
    }


def _sampling_lines(s: dict[str, Any]) -> list[str]:
    lines = [
        f"## Warp-sampling check on `{s['split']}` ({s['n_frames']} frames, `{s['platform']}`)",
        "",
        "Depth-prompted SAM 2.1; only the compensation unwarp's resampling differs. "
        "Selects nothing.",
        "",
        "| Cell | Variant | F1@0.5 | vs GT p95 mm | motion-only p95 (UCB95) mm |",
        "|---|---|---|---|---|",
    ]
    for cell, c in s["cells"].items():
        for v, x in c["variants"].items():
            mo = x["motion_only"]
            lines.append(
                f"| {cell} | `{v}` | {_f(x['f1_at_50'], 3)} | {_f(x['centroid_vs_gt']['p95_mm'])} "
                f"| {_f(mo['p95_mm'])} ({_f(mo['p95_ucb95_mm'])}) |"
            )
    lines += [
        "",
        "Paired scene-cluster bootstrap, `nearest − bilinear` p95 (mm, [95% CI]):",
        "",
        "| Cell | motion-only | vs GT | n paired |",
        "|---|---|---|---|",
    ]
    for cell, c in s["cells"].items():
        d = c["nearest_minus_bilinear_p95_mm"]
        mo, gt = d["motion"], d["gt"]
        lines.append(
            f"| {cell} | {_f(mo['point'])} [{_f(mo['ci95_low'])}, {_f(mo['ci95_high'])}] "
            f"| {_f(gt['point'])} [{_f(gt['ci95_low'])}, {_f(gt['ci95_high'])}] | {c['n_paired']} |"
        )
    return [*lines, ""]


def build_r1_summary(art_dir: Path, repo_root: Path) -> dict[str, Any]:
    timing_path = art_dir / "stress_timing.json"
    tuning_name = "edge_tuning_val.json"
    stress = _load([p for p in sorted(art_dir.glob("stress_*.json")) if p != timing_path], "method")
    edges = _load(
        [p for p in sorted(art_dir.glob("edge_*.json")) if p.name != tuning_name], "candidate"
    )
    order = [m for m in STRESS_ORDER if m in stress] + sorted(set(stress) - set(STRESS_ORDER))
    recs = [stress[m][1] for m in order] + [edges[e][1] for e in sorted(edges)]
    locks = {r["lock_content_sha256"] for r in recs}
    stress_locks = {r["stress_lock_content_sha256"] for r in recs}
    if len(locks) > 1 or len(stress_locks) > 1:
        raise ValueError(f"mixed lockfiles: {locks} / {stress_locks}")

    def rel(p: Path) -> str:
        return p.resolve().relative_to(repo_root.resolve()).as_posix()

    sources = [{"file": rel(stress[m][0]), "sha256": sha256_file(stress[m][0])} for m in order]
    timing: dict[str, Any] | None = None
    if timing_path.exists():
        t = json.loads(timing_path.read_text())
        sources.append({"file": rel(timing_path), "sha256": sha256_file(timing_path)})
        timing = {
            "platform": t["platform"],
            "gpu_name": t["provenance_sweep"].get("gpu_name"),
            "segments": {s: t[s] for s in TIMING_SEGMENTS if s in t},
        }
    edge_rows = []
    for e in sorted(edges):
        p, r = edges[e]
        sources.append({"file": rel(p), "sha256": sha256_file(p)})
        blk = _method_block(r)
        blk.update(
            {
                "candidate": e,
                "family": r["model"].get("family"),
                "threshold": r["model"].get("threshold"),
                "platform": r["provenance"]["platform"],
                "gpu_name": r["provenance"].get("gpu_name"),
                "latency": r["latency"],
            }
        )
        edge_rows.append(blk)
    sampling = None
    sampling_path = art_dir / "sampling_check_val.json"
    if sampling_path.exists():
        sampling = _sampling_block(json.loads(sampling_path.read_text()))
        sources.append({"file": rel(sampling_path), "sha256": sha256_file(sampling_path)})
    return {
        "schema": "rgbd-r1-summary/v1",
        "split": "test_eval",
        "lock_content_sha256": locks.pop() if locks else None,
        "stress_lock_content_sha256": stress_locks.pop() if stress_locks else None,
        "sources": sources,
        "methods": {m: _method_block(stress[m][1]) for m in order},
        "platform": stress[order[0]][1]["provenance_sweep"]["platform"] if order else None,
        "timing": timing,
        "edge_candidates": edge_rows,
        "sampling_check_val": sampling,
    }


def _h1_lines(summary: dict[str, Any]) -> list[str]:
    lines = [
        "## H1 verdicts (pre-registered rule; motion-only is the primary measure)",
        "",
        "Rule: in every moving cell, uncompensated (`none`) p95 > 3.0 mm AND `per_row` p95 UCB95 "
        "< 3.0 mm.",
        "",
        "| Method | motion-only (primary) | vs GT (secondary) | failing cells (motion-only) |",
        "|---|---|---|---|",
    ]
    for m, b in summary["methods"].items():
        if b["h1"] is None:
            lines.append(f"| `{m}` | control: {b['note'] or 'motion-immune'} | — | — |")
            continue
        hm, hg = b["h1"]["motion"], b["h1"]["gt"]
        fail = hm["failing_cells"]
        failing = ", ".join(
            [f"{c} (no inflation)" for c in fail["no_inflation"]]
            + [f"{c} (not restored)" for c in fail["not_restored"]]
        )
        lines.append(f"| `{m}` | **{hm['verdict']}** | {hg['verdict']} | {failing or '—'} |")
    return lines


def _matrix_lines(name: str, b: dict[str, Any]) -> list[str]:
    st = b["static"]
    c = st["centroid_vs_gt"]
    lines = [
        f"### `{name}`" + (" (oracle: uses GT boxes)" if b.get("uses_gt_at_inference") else ""),
        "",
        f"Static `v000`: F1@0.5 {_f(st['f1_at_50'], 3)}, centroid vs GT p95 "
        f"{_f(c['p95_mm'])} mm (UCB95 {_f(c['p95_ucb95_mm'])}), n = {c['n']}.",
        "",
    ]
    if b["motion_immune"]:
        return [*lines, f"Motion-immune control: {b['note']}.", ""]
    lines += [
        "| Cell | Mode | F1@0.5 | vs GT p95 (UCB95) mm | motion-only p50 / p95 (UCB95) / max mm "
        "| motion-only ≤ 3 mm | n motion |",
        "|---|---|---|---|---|---|---|",
    ]
    for cell, modes in b["cells"].items():
        for m, r in modes.items():
            g, mo = r["centroid_vs_gt"], r["motion_only"]
            lines.append(
                f"| {cell} | `{m}` | {_f(r['f1_at_50'], 3)} "
                f"| {_f(g['p95_mm'])} ({_f(g['p95_ucb95_mm'])}) "
                f"| {_f(mo['p50_mm'])} / {_f(mo['p95_mm'])} ({_f(mo['p95_ucb95_mm'])}) / "
                f"{_f(mo['max_mm'], 1)} | {_f(mo['frac_le_3mm'], 3)} | {mo['n']} |"
            )
    lines += [
        "",
        "Paired scene-cluster bootstrap, `per_row − none` (negative = compensation helps):",
        "",
        "| Cell | motion-only p95 diff mm [95% CI] | vs GT p95 diff mm [95% CI] | n paired |",
        "|---|---|---|---|",
    ]
    for cell, per in b["comparisons"].items():
        cmp_ = per.get("per_row-none")
        if not cmp_:
            continue
        mo, gt = cmp_["motion"]["p95_diff_mm"], cmp_["gt"]["p95_diff_mm"]
        lines.append(
            f"| {cell} | {_f(mo['point'])} [{_f(mo['ci95_low'])}, {_f(mo['ci95_high'])}] "
            f"| {_f(gt['point'])} [{_f(gt['ci95_low'])}, {_f(gt['ci95_high'])}] "
            f"| {cmp_['motion']['n_paired']} |"
        )
    return lines + [""]


def _lat(lat: dict[str, Any]) -> str:
    return (
        f"{_f(lat.get('p50_ms'), 1)} / {_f(lat.get('p95_ms'), 1)} / {_f(lat.get('p99_ms'), 1)} "
        f"/ {_f(lat.get('max_ms'), 1)}"
    )


def render_r1_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "<!-- generated by `uv run python -m rgbd_lab.stress.summary`; do not edit -->",
        "# R1 motion stress, compensation and edge screening on `test_eval`",
        "",
        f"Lockfiles: `rgbd-eval-v1` content `{summary['lock_content_sha256']}`; "
        f"`motion-stress-v1` content `{summary['stress_lock_content_sha256']}`. "
        f"Sweep platform: `{summary['platform']}`.",
        "",
    ]
    if summary["methods"]:
        lines += _h1_lines(summary) + ["", "## Cell × fusion-mode matrix", ""]
        for name, b in summary["methods"].items():
            lines += _matrix_lines(name, b)
    t = summary.get("timing")
    if t:
        lines += [
            f"## Timing on `{t['platform']}` ({t['gpu_name']}), batch 1, Rule 1",
            "",
            "| Segment | n | p50 / p95 / p99 / max ms | miss 33.3 ms | miss 10 ms |",
            "|---|---|---|---|---|",
        ]
        for s, lat in t["segments"].items():
            lines.append(
                f"| `{s}` | {lat['n_timed']} | {_lat(lat)} | {_f(lat['miss_rate_33ms'], 3)} "
                f"| {_f(lat['miss_rate_10ms'], 3)} |"
            )
        lines.append("")
    if summary["edge_candidates"]:
        lines += [
            "## Zero-shot edge candidates",
            "",
            "Static `test_eval`, with Rule-1 timing:",
            "",
            "| Candidate | thr (val_tune) | F1@0.5 | F1@0.75 | mAP | centroid p95 (UCB95) mm "
            "| p50 / p95 / p99 / max ms | miss 33.3 / 10 ms | peak VRAM GiB | platform |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for e in summary["edge_candidates"]:
            st, lat = e["static"], e["latency"]
            c = st["centroid_vs_gt"]
            lines.append(
                f"| `{e['candidate']}` | {_f(e['threshold'])} | {_f(st['f1_at_50'], 3)} "
                f"| {_f(st['f1_at_75'], 3)} | {_f(st['map_50_95'], 3)} "
                f"| {_f(c['p95_mm'])} ({_f(c['p95_ucb95_mm'])}) | {_lat(lat)} "
                f"| {_f(lat['miss_rate_33ms'], 3)} / {_f(lat['miss_rate_10ms'], 3)} "
                f"| {_f(lat.get('peak_vram_gib'))} | `{e['platform']}` |"
            )
        lines += [
            "",
            "Moving screen cells (F1@0.5 · motion-only p95 mm):",
            "",
            "| Candidate | Cell | `none` | `per_row` |",
            "|---|---|---|---|",
        ]
        for e in summary["edge_candidates"]:
            for cell, modes in e["cells"].items():
                vals = []
                for m in ("none", "per_row"):
                    r = modes.get(m)
                    vals.append(
                        "—"
                        if r is None
                        else f"{_f(r['f1_at_50'], 3)} · {_f(r['motion_only']['p95_mm'])}"
                    )
                lines.append(f"| `{e['candidate']}` | {cell} | {vals[0]} | {vals[1]} |")
        lines.append("")
    if summary.get("sampling_check_val"):
        lines += _sampling_lines(summary["sampling_check_val"])
    lines += ["Sources:", ""]
    lines += [f"- `{s['file']}` (sha256 `{s['sha256'][:16]}…`)" for s in summary["sources"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    art = repo / "artifacts" / "r1"
    summary = build_r1_summary(art, repo)
    (art / "r1_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    out = repo / "artifacts" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "r1_stress.md").write_text(render_r1_markdown(summary), encoding="utf-8")
    print("wrote artifacts/r1/r1_summary.json and artifacts/summary/r1_stress.md")


if __name__ == "__main__":
    main()
