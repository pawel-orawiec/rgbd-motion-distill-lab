"""Gate R2 summary tables, generated from committed JSON evidence in ``artifacts/r2/``.

Reads the Teacher choice, the per-arm training summaries, the ``val_tune`` freeze, the
``test_eval`` reports (``stress_<arm>.json``, ``comparisons.json``, ``student_timing.json``)
and the R1 summary for the reference methods. Writes ``artifacts/r2/r2_summary.json`` (with a
SHA-256 pointer to every source) and ``artifacts/summary/r2_distill.md``.
Run: ``uv run python -m rgbd_lab.distill.summary``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rgbd_lab.data.bop import sha256_file
from rgbd_lab.data.stress import STATIC_CELL
from rgbd_lab.stress.report import STATIC_MODE
from rgbd_lab.stress.summary import _centroid, _f, _lat, _matrix_lines, _method_block

ARM_ORDER = ("student_static", "student_motion_aware", "student_gt_ref")
REFS = ("depth_geometric", "sam2_depth_prompted")
REGIMES = ("isolated", "cluttered_touching")
TIMING_KEYS = ("height_channel",)


def _ci(d: dict[str, Any], nd: int = 3) -> str:
    return f"{_f(d['point'], nd)} [{_f(d['ci95_low'], nd)}, {_f(d['ci95_high'], nd)}]"


def _f1_regimes(agg: dict[str, Any]) -> dict[str, Any]:
    f = agg["f1_at_50"]
    return {g: f[g].get("f1") for g in ("overall", *REGIMES) if g in f}


def _train_row(rec: dict[str, Any], val: dict[str, Any]) -> dict[str, Any]:
    sel = rec["selection"]
    vm = sel["val_metrics"]
    arm = rec["arm"]
    return {
        "arm": arm,
        "labels": rec["labels"],
        "motion": rec["motion"],
        "epochs": rec["run_meta"]["settings"]["epochs"],
        "wall_h": rec["run_meta"]["wall_seconds"] / 3600.0,
        "selected_epoch": int(sel["epoch"]) + 1,
        "val_mask_map_50_95": vm.get("val/ema_segm_mAP_50_95", vm.get("val/segm_mAP_50_95")),
        "curve_consistent": sel["consistent_with_curve"],
        "checkpoint_sha256": rec["checkpoint"]["sha256"],
        "frozen": val["frozen_checkpoints"].get(arm) == rec["checkpoint"]["sha256"],
        "threshold": val["arms"][arm]["chosen_threshold"],
    }


def _val_block(v: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for part in ("clean", "motion_m0"):
        agg = v[part]
        out[part] = {
            "f1_at_50": _f1_regimes(agg),
            "map_50_95": agg.get("map_50_95"),
            "centroid_vs_gt": _centroid(agg["centroid_3d"]["overall"]),
        }
    return out


def _cmp_row(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "f1_a": c["f1_overall"]["f1_a"],
        "f1_b": c["f1_overall"]["f1_b"],
        "f1_diff": c["f1_overall"]["diff"],
        "touching_f1_a": c["f1_touching"]["f1_a"],
        "touching_f1_b": c["f1_touching"]["f1_b"],
        "touching_f1_diff": c["f1_touching"]["diff"],
        "centroid_p95_diff_mm": c["centroid_vs_gt"]["p95_diff_mm"],
        "n_paired": c["centroid_vs_gt"]["n_paired"],
    }


def _h2(h: dict[str, Any]) -> dict[str, Any]:
    return {
        "verdict": h["verdict"],
        "rule": h["rule"],
        "checks": h["checks"],
        "touching_f1": {"student": h["touching_f1"]["f1_a"], "depth": h["touching_f1"]["f1_b"]},
        "touching_f1_diff": h["touching_f1"]["diff"],
        "isolated_f1": {"student": h["isolated_f1"]["f1_a"], "depth": h["isolated_f1"]["f1_b"]},
        "gap": h["gap"],
        "centroid_p95_diff_mm": h["centroid_vs_gt"]["p95_diff_mm"],
    }


def _h3(h: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"verdict": h["verdict"], "rule": h["rule"], "cells": h["cells"]}
    for mode in ("none", "per_row"):
        m = h[mode]
        out[mode] = {
            "f1": {"motion_aware": m["f1"]["f1_a"], "static": m["f1"]["f1_b"]},
            "f1_diff": m["f1"]["diff"],
            "centroid_p95_diff_mm": m["centroid_vs_gt"]["p95_diff_mm"],
            "both_better": m["both_better"],
        }
    return out


def build_r2_summary(art_dir: Path, repo_root: Path) -> dict[str, Any]:
    def rel(p: Path) -> str:
        return p.resolve().relative_to(repo_root.resolve()).as_posix()

    sources: list[dict[str, str]] = []

    def load(p: Path) -> dict[str, Any]:
        sources.append({"file": rel(p), "sha256": sha256_file(p)})
        rec: dict[str, Any] = json.loads(p.read_text())
        return rec

    teacher = load(art_dir / "teacher_choice_val.json")
    val = load(art_dir / "val_students.json")
    arms = [a for a in ARM_ORDER if a in val["frozen_checkpoints"]]
    train = [_train_row(load(art_dir / f"train_{a}.json"), val) for a in arms]
    out: dict[str, Any] = {
        "schema": "rgbd-r2-summary/v1",
        "lock_content_sha256": val["lock_content_sha256"],
        "teacher_choice": {
            "rule": teacher["rule"],
            "chosen": teacher["chosen"],
            "val_tune_f1_at_50": teacher["f1_at_50"],
        },
        "training": train,
        "val_tune": {
            "platform": val["provenance"]["platform"],
            "objective": val["objective"],
            "size_rule": val["size_rule"],
            "arms": {a: _val_block(val["arms"][a]) for a in arms},
        },
        "test_eval": None,
        "sources": sources,
    }
    comps_path = art_dir / "comparisons.json"
    if not comps_path.exists():
        return out
    stress = {a: load(art_dir / f"stress_{a}.json") for a in arms}
    comps = load(comps_path)
    timing = load(art_dir / "student_timing.json")
    locks = {r["lock_content_sha256"] for r in (*stress.values(), comps, timing)}
    if locks != {val["lock_content_sha256"]}:
        raise ValueError(f"mixed lockfiles: {locks}")
    cmp_ = comps["comparisons"]
    static_key = f"{STATIC_CELL}/{STATIC_MODE}"
    static_rows = {}
    for a in arms:
        st = stress[a]["static"]
        static_rows[a] = {
            "f1_at_50": _f1_regimes(st),
            "map_50_95": st.get("map_50_95"),
            "centroid_vs_gt": _centroid(st["centroid_3d"]["overall"]),
            "threshold": stress[a]["threshold"],
        }
    ref_static = {}
    for ref in REFS:
        c = cmp_[f"{arms[0]}-{ref}"][static_key]
        ref_static[ref] = {
            "f1_at_50": {
                "overall": c["f1_overall"]["f1_b"],
                "cluttered_touching": c["f1_touching"]["f1_b"],
            }
        }
    out["test_eval"] = {
        "platform": comps["provenance_sweep"]["platform"],
        "gpu_name": comps["provenance_sweep"].get("gpu_name"),
        "stress_lock_content_sha256": comps["stress_lock_content_sha256"],
        "r1_sweep_file_sha256": comps.get("r1_sweep_file_sha256"),
        "static": static_rows,
        "reference_static": ref_static,
        "h2": _h2(comps["verdicts"]["h2"]) if "h2" in comps["verdicts"] else None,
        "h3": _h3(comps["verdicts"]["h3"]) if "h3" in comps["verdicts"] else None,
        "arms": {a: _method_block(stress[a]) for a in arms},
        "paired": {
            name: {key: _cmp_row(c) for key, c in per.items()} for name, per in cmp_.items()
        },
        "timing": {
            "platform": timing["platform"],
            "scope": timing["scope"],
            "peak_vram_gib": timing["peak_vram_gib"],
            "segments": {
                k: v for k, v in timing.items() if k in TIMING_KEYS or k.startswith("predict_")
            },
        },
    }
    return out


def _training_lines(s: dict[str, Any]) -> list[str]:
    t = s["teacher_choice"]
    f1 = ", ".join(f"`{k}` {_f(v, 3)}" for k, v in t["val_tune_f1_at_50"].items())
    lines = [
        "## Teacher and training",
        "",
        f"Teacher labelling `train_distill`: **`{t['chosen']}`** (`val_tune` F1@0.5: {f1}). "
        f"Rule: {t['rule']}.",
        "",
        "| Arm | labels | motion | epochs | wall h | selected epoch | val mask mAP@50:95 "
        "| threshold (val_tune) | checkpoint SHA-256 | frozen |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s["training"]:
        lines.append(
            f"| `{r['arm']}` | {r['labels']} | {'yes' if r['motion'] else 'no'} | {r['epochs']} "
            f"| {_f(r['wall_h'])} | {r['selected_epoch']} | {_f(r['val_mask_map_50_95'], 4)} "
            f"| {_f(r['threshold'])} | `{r['checkpoint_sha256'][:12]}…` "
            f"| {'yes' if r['frozen'] else 'NO'} |"
        )
    v = s["val_tune"]
    sr = v["size_rule"]
    lines += [
        "",
        f"## `val_tune` freeze ({v['platform']})",
        "",
        f"Threshold objective: {v['objective']}. Size rule: {sr['rule']} → Nano F1 "
        f"{_f(sr['student_static_nano_f1'], 3)} vs. depth {_f(sr['depth_geometric_f1'], 3)}: "
        f"**{'switch to Small' if sr['switch_to_small'] else 'Nano stays'}**.",
        "",
        "| Arm | part | F1@0.5 overall | isolated | touching | mAP@50:95 "
        "| centroid p95 (UCB95) mm |",
        "|---|---|---|---|---|---|---|",
    ]
    for a, b in v["arms"].items():
        for part, r in b.items():
            f, c = r["f1_at_50"], r["centroid_vs_gt"]
            lines.append(
                f"| `{a}` | {part} | {_f(f.get('overall'), 3)} | {_f(f.get('isolated'), 3)} "
                f"| {_f(f.get('cluttered_touching'), 3)} | {_f(r['map_50_95'], 3)} "
                f"| {_f(c['p95_mm'])} ({_f(c['p95_ucb95_mm'])}) |"
            )
    return [*lines, ""]


def _test_lines(t: dict[str, Any]) -> list[str]:
    lines = [
        f"## `test_eval` (scored once; {t['platform']}, {t['gpu_name']})",
        "",
        "### Static frames",
        "",
        "| Method | F1@0.5 overall | isolated | touching | mAP@50:95 | centroid p95 (UCB95) mm |",
        "|---|---|---|---|---|---|",
    ]
    for a, r in t["static"].items():
        f, c = r["f1_at_50"], r["centroid_vs_gt"]
        lines.append(
            f"| `{a}` | {_f(f.get('overall'), 3)} | {_f(f.get('isolated'), 3)} "
            f"| {_f(f.get('cluttered_touching'), 3)} | {_f(r['map_50_95'], 3)} "
            f"| {_f(c['p95_mm'])} ({_f(c['p95_ucb95_mm'])}) |"
        )
    for ref, r in t["reference_static"].items():
        f = r["f1_at_50"]
        lines.append(
            f"| `{ref}` (R1) | {_f(f.get('overall'), 3)} | — "
            f"| {_f(f.get('cluttered_touching'), 3)} "
            "| — | see R1 summary |"
        )
    h2 = t.get("h2")
    if h2:
        ch = h2["checks"]
        lines += [
            "",
            f"### H2: **{h2['verdict']}**",
            "",
            f"Rule: {h2['rule']}.",
            "",
            "| Check | value | passes |",
            "|---|---|---|",
            f"| touching F1 gain vs. depth [95% CI] | {_ci(h2['touching_f1_diff'])} "
            f"| {'yes' if ch['touching_f1_gain_ci_above_0'] else 'no'} |",
            f"| isolated − touching gap: student vs. depth | {_f(h2['gap']['student'], 3)} vs. "
            f"{_f(h2['gap']['depth_geometric'], 3)} "
            f"| {'yes' if ch['gap_at_most_half_of_depth'] else 'no'} |",
            f"| centroid p95 diff vs. depth, mm [95% CI] | {_ci(h2['centroid_p95_diff_mm'], 2)} "
            f"| {'yes' if ch['centroid_p95_not_worse_by_1mm'] else 'no'} |",
        ]
    h3 = t.get("h3")
    if h3:
        lines += [
            "",
            f"### H3: **{h3['verdict']}**",
            "",
            f"Rule: {h3['rule']}. Cells: {', '.join(h3['cells'])}.",
            "",
            "| Mode | F1 motion-aware / static | F1 diff [95% CI] | centroid p95 diff mm [95% CI] "
            "| both better |",
            "|---|---|---|---|---|",
        ]
        for mode in ("none", "per_row"):
            m = h3[mode]
            lines.append(
                f"| `{mode}`{' (verdict)' if mode == 'none' else ''} "
                f"| {_f(m['f1']['motion_aware'], 3)} / {_f(m['f1']['static'], 3)} "
                f"| {_ci(m['f1_diff'])} | {_ci(m['centroid_p95_diff_mm'], 2)} "
                f"| {'yes' if m['both_better'] else 'no'} |"
            )
    lines += [
        "",
        "### Paired comparisons by cell",
        "",
        "Differences are first − second, paired by frame, scene-cluster bootstrap 95% CI.",
        "",
    ]
    for name, per in t["paired"].items():
        lines += [
            f"#### `{name}`",
            "",
            "| Cell / mode | F1 a / b | F1 diff [CI] | touching F1 a / b | touching diff [CI] "
            "| centroid p95 diff mm [CI] |",
            "|---|---|---|---|---|---|",
        ]
        for key, r in per.items():
            lines.append(
                f"| {key} | {_f(r['f1_a'], 3)} / {_f(r['f1_b'], 3)} | {_ci(r['f1_diff'])} "
                f"| {_f(r['touching_f1_a'], 3)} / {_f(r['touching_f1_b'], 3)} "
                f"| {_ci(r['touching_f1_diff'])} | {_ci(r['centroid_p95_diff_mm'], 2)} |"
            )
        lines.append("")
    lines += ["### Cell × fusion-mode matrix per student", ""]
    for a, b in t["arms"].items():
        lines += _matrix_lines(a, b)
    tm = t["timing"]
    lines += [
        f"### Timing on `{tm['platform']}` (Rule 1; {tm['scope']}; peak VRAM "
        f"{_f(tm['peak_vram_gib'])} GiB)",
        "",
        "| Segment | n | p50 / p95 / p99 / max ms | miss 33.3 ms | miss 10 ms |",
        "|---|---|---|---|---|",
    ]
    for k, lat in tm["segments"].items():
        lines.append(
            f"| `{k}` | {lat['n_timed']} | {_lat(lat)} | {_f(lat['miss_rate_33ms'], 3)} "
            f"| {_f(lat['miss_rate_10ms'], 3)} |"
        )
    return [*lines, ""]


def render_r2_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "<!-- generated by `uv run python -m rgbd_lab.distill.summary`; do not edit -->",
        "# R2 distillation and motion training",
        "",
        f"Lockfile `rgbd-eval-v1` content `{summary['lock_content_sha256']}`.",
        "",
    ]
    lines += _training_lines(summary)
    if summary["test_eval"]:
        lines += _test_lines(summary["test_eval"])
    lines += ["Sources:", ""]
    lines += [f"- `{s['file']}` (sha256 `{s['sha256'][:16]}…`)" for s in summary["sources"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    art = repo / "artifacts" / "r2"
    summary = build_r2_summary(art, repo)
    (art / "r2_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    out = repo / "artifacts" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "r2_distill.md").write_text(render_r2_markdown(summary), encoding="utf-8")
    print("wrote artifacts/r2/r2_summary.json and artifacts/summary/r2_distill.md")


if __name__ == "__main__":
    main()
