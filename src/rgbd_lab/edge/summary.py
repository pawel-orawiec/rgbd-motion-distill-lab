"""Gate R3 summary tables, generated from committed JSON evidence in ``artifacts/r3/``.

Reads the ``val_tune`` variant matrix and selection (``variants_val.json``), the kernel parity
record (``kernel_parity.json``), the one-time ``test_eval`` record with H4
(``variants_test.json``), the roofline timings (``roofline_<platform>.json``) and the VLM crop
test (``vlm_crops.json``). Earlier ``val_tune`` runs and ``test_eval`` records kept in
``history/`` are summarised as history rows. Missing files are reported as pending. Writes
``artifacts/r3/r3_summary.json`` (with a SHA-256 pointer to every source) and
``artifacts/summary/r3_edge.md``. Run: ``uv run python -m rgbd_lab.edge.summary``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rgbd_lab.data.bop import sha256_file
from rgbd_lab.stress.summary import _f, _lat

STAGES = ("plane", "prep", "predict", "centroids", "e2e")
BASELINE = "bf16_eager+torch_prep"


def _read(art: Path, name: str, sources: list[dict[str, str]], repo: Path) -> Any:
    p = art / name
    if not p.exists():
        return None
    sources.append({"file": str(p.relative_to(repo)), "sha256": sha256_file(p)})
    return json.loads(p.read_text())


def _platform(rec: dict[str, Any]) -> str:
    return str(rec.get("provenance", {}).get("platform", "unknown"))


def _acc_cell(chk: dict[str, Any]) -> dict[str, Any]:
    return {
        "f1": chk["f1_variant"],
        "f1_reference": chk["f1_reference"],
        "rel_f1_loss": chk["rel_f1_loss"],
        "drift_p95_mm": chk["centroid_drift_p95_mm"],
        "passes": bool(chk["passes"]),
    }


def _stage_row(t: dict[str, Any]) -> dict[str, Any]:
    return {s: {k: t[s].get(k) for k in ("p50_ms", "p99_ms")} for s in STAGES if s in t}


def _fingerprint_drift(rec: dict[str, Any]) -> dict[str, Any] | None:
    """Largest change of each variant's fixed-frame top scores over its own sweep."""
    fps = rec.get("fingerprints")
    if not fps:
        return None
    return {n: f.get("max_abs_change_after_sweep") for n, f in fps.items()}


def build_val(v: dict[str, Any]) -> dict[str, Any]:
    refs = list(next(iter(v["accuracy"].values())).keys()) if v["accuracy"] else []
    variants: dict[str, Any] = {}
    for n, t in v["timing"].items():
        row: dict[str, Any] = {"stages": _stage_row(t), "e2e": t["e2e"]}
        if n in v["accuracy"]:
            row["accuracy"] = {
                r: {c: _acc_cell(chk) for c, chk in per.items()}
                for r, per in v["accuracy"][n].items()
            }
        if n in v["candidates"]:
            row["passes_limits"] = bool(v["candidates"][n]["passes"])
        if n in v.get("not_selectable", {}):
            row["not_selectable"] = v["not_selectable"][n]
        if n in v["variants"]:
            info = v["variants"][n]
            row["build"] = {
                k: info[k]
                for k in ("backend", "dtype", "compiled", "build_seconds", "timing_valid")
                if k in info
            }
            if "quant" in info:
                q = info["quant"]
                row["build"]["quant"] = {
                    k: q[k]
                    for k in ("config", "granularity", "n_linear_quantized", "n_linear_total")
                }
        if n in v.get("numeric_parity_vs_fp32_eager", {}):
            row["numeric_parity_vs_fp32_eager"] = v["numeric_parity_vs_fp32_eager"][n]
        variants[n] = row
    return {
        "platform": _platform(v),
        "git_commit": v["provenance"].get("git_commit"),
        "n_frames": v["n_frames"],
        "conditions": v["conditions"],
        "references": refs,
        "calibration": v["calibration"],
        "variants_failed": v["variants_failed"],
        "variants": variants,
        "selection": v["selection"],
        "peak_vram_gib": v["peak_vram_gib"],
        "isolation": v.get("isolation"),
        "fingerprint_drift": _fingerprint_drift(v),
    }


def build_kernel(k: dict[str, Any]) -> dict[str, Any]:
    return {
        "platform": _platform(k),
        "n_frame_conditions": k["n_frame_conditions"],
        "float_parity": k["vs_torch_reference"]["float_parity"],
        "u8_vs_torch_reference": {
            x: k["vs_torch_reference"][x] for x in ("max_level_diff", "max_frac_pixels_differing")
        },
        "u8_vs_r2_path": k["vs_r2_path"],
        "prep_timing": k["prep_timing"],
    }


def build_test(t: dict[str, Any]) -> dict[str, Any]:
    return {
        "platform": _platform(t),
        "git_commit": t["provenance"].get("git_commit"),
        "selected": t["selected"],
        "n_frames": t["n_frames"],
        "conditions": t["conditions"],
        "variants_failed": t["variants_failed"],
        "timing_e2e": t["timing_e2e"],
        "accuracy_vs_fp32_vendor": {
            n: {c: _acc_cell(chk) for c, chk in per.items()}
            for n, per in t["accuracy_vs_fp32_vendor"].items()
        },
        "h4": t["h4"],
        "peak_vram_gib": t["peak_vram_gib"],
        "record": t.get("record", 1),
        "record_reason": t.get("record_reason"),
        "isolation": t.get("isolation"),
        "fingerprint_drift": _fingerprint_drift(t),
    }


def _test_history_row(label: str, t: dict[str, Any]) -> dict[str, Any]:
    sel = t["selected"]
    acc = t["accuracy_vs_fp32_vendor"]
    h4 = t.get("h4") or {}
    return {
        "record": label,
        "git_commit": t["provenance"].get("git_commit"),
        "isolated": bool(t.get("isolation")),
        "selected": sel,
        "selected_p99_ms": t["timing_e2e"].get(sel, {}).get("p99_ms"),
        "static_f1": {
            n: next((c["f1_variant"] for k, c in per.items() if k.endswith("static")), None)
            for n, per in acc.items()
        },
        "reference_static_f1": next(
            (c["f1_reference"] for k, c in acc.get(sel, {}).items() if k.endswith("static")), None
        ),
        "h4_verdict": h4.get("verdict"),
    }


def build_roofline(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "platform": _platform(r),
        "gpu_name": r["provenance"].get("gpu_name"),
        "condition": r["condition"],
        "n_frames": r["n_frames"],
        "timing": r["timing"],
        "kernel_bandwidth": r["kernel_bandwidth"],
        "variants_failed": r["variants_failed"],
    }


def _history_row(label: str, v: dict[str, Any]) -> dict[str, Any]:
    sel = v["selection"]["selected"]
    t = v["timing"]
    base = t.get(BASELINE, {}).get("e2e", {}).get("p99_ms")
    p99 = t[sel]["e2e"]["p99_ms"] if sel in t else None
    return {
        "run": label,
        "git_commit": v["provenance"].get("git_commit"),
        "selected": sel,
        "stages_p50_ms": {s: t[sel][s]["p50_ms"] for s in STAGES} if sel in t else None,
        "e2e_p99_ms": p99,
        "baseline_p99_ms": base,
        "speedup_vs_baseline": base / p99 if base and p99 else None,
    }


def build_r3_summary(art: Path, repo: Path) -> dict[str, Any]:
    sources: list[dict[str, str]] = []
    history = [
        _history_row(p.name.split("_")[1], _read(art / "history", p.name, sources, repo))
        for p in sorted((art / "history").glob("val_run*_variants_val.json"))
    ]
    val = _read(art, "variants_val.json", sources, repo)
    if val is not None:
        history.append(_history_row("final", val))
    kernel = _read(art, "kernel_parity.json", sources, repo)
    test = _read(art, "variants_test.json", sources, repo)
    test_history = [
        _test_history_row(p.name.split("_")[1], _read(art / "history", p.name, sources, repo))
        for p in sorted((art / "history").glob("test_record*_variants_test.json"))
    ]
    if test is not None:
        test_history.append(_test_history_row(f"record{test.get('record', 1)}", test))
    roofs = [
        build_roofline(_read(art, p.name, sources, repo))
        for p in sorted(art.glob("roofline_*.json"))
    ]
    vlm = _read(art, "vlm_crops.json", sources, repo)
    return {
        "lock_content_sha256": None if val is None else val["lock_content_sha256"],
        "checkpoint": None if val is None else val["checkpoint"],
        "val_tune": None if val is None else build_val(val),
        "val_history": history,
        "kernel": None if kernel is None else build_kernel(kernel),
        "test_eval": None if test is None else build_test(test),
        "test_history": test_history,
        "roofline": roofs,
        "vlm": None
        if vlm is None
        else {
            "platform": _platform(vlm),
            "model": vlm["model"],
            "split": vlm["split"],
            "cell": vlm["cell"],
            "sampling": vlm["sampling"],
            "scores": vlm["scores"],
        },
        "sources": sources,
    }


# ----------------------------------------------------------------------------- markdown


def _ci(d: dict[str, Any], nd: int = 3) -> str:
    return f"{_f(d.get('point'), nd)} [{_f(d.get('ci95_low'), nd)}, {_f(d.get('ci95_high'), nd)}]"


def _yes(b: Any) -> str:
    return "yes" if b else "no"


def _val_lines(v: dict[str, Any]) -> list[str]:
    sel = v["selection"]
    lines = [
        f"## `val_tune` variant matrix on `{v['platform']}` (commit `{str(v['git_commit'])[:7]}`)",
        "",
        f"{v['n_frames']} frames × {len(v['conditions'])} conditions "
        f"({', '.join(f'`{c}`' for c in v['conditions'])}); batch 1; Rule-1 timing per stage "
        f"(synchronised boundaries); peak VRAM {_f(v['peak_vram_gib'])} GiB. Every variant "
        "except the H4 baseline row uses the fused Triton pre-processing.",
        "",
        "### Stage latency, p50 / p99 ms",
        "",
        "| Variant | plane | prep | network + post | centroids | end to end | miss 10 ms "
        "| limits met |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, r in v["variants"].items():
        st = r["stages"]
        cells = " | ".join(
            f"{_f(st[s]['p50_ms'])} / {_f(st[s]['p99_ms'])}" if s in st else "—" for s in STAGES
        )
        lim = (
            r.get("not_selectable", "")
            and "not selectable"
            or ("—" if "passes_limits" not in r else _yes(r["passes_limits"]))
        )
        lines.append(f"| `{n}` | {cells} | {_f(r['e2e']['miss_rate_10ms'], 3)} | {lim} |")
    lines += [
        "",
        "### Accuracy against both references (relative F1 loss < 1.5%, centroid drift p95 "
        "< 0.3 mm)",
        "",
        "Worst cell per reference; F1 is the variant's overall F1@0.5 in that cell.",
        "",
        "| Variant | ref | worst rel. F1 loss | worst drift p95 mm | all cells pass |",
        "|---|---|---|---|---|",
    ]
    for n, r in v["variants"].items():
        for ref, per in r.get("accuracy", {}).items():
            loss = max(c["rel_f1_loss"] for c in per.values())
            drift = max(c["drift_p95_mm"] for c in per.values())
            ok = all(c["passes"] for c in per.values())
            lines.append(f"| `{n}` | `{ref}` | {_f(loss, 4)} | {_f(drift, 3)} | {_yes(ok)} |")
    lines += [
        "",
        "### Numeric parity against `fp32_eager` (64 static frames)",
        "",
        "Raw output differences depend on query order, which lower precision can change in a "
        "two-stage DETR; the sorted top-20 query scores are order-free.",
        "",
        "| Variant | top-20 score max | box max / mean | logit max / mean "
        "| mask logit max / mean |",
        "|---|---|---|---|---|",
    ]
    for n, r in v["variants"].items():
        p = r.get("numeric_parity_vs_fp32_eager")
        if not p:
            continue
        lines.append(
            f"| `{n}` | {_f(p['top_scores_max'], 3)} | {_f(p['boxes_max'], 3)} / "
            f"{_f(p['boxes_mean'], 4)} | {_f(p['logits_max'], 2)} / {_f(p['logits_mean'], 3)} "
            f"| {_f(p['mask_logits_max'], 1)} / {_f(p['mask_logits_mean'], 2)} |"
        )
    lines += [
        "",
        "### Builds",
        "",
        "| Variant | backend | quantisation | build s |",
        "|---|---|---|---|",
    ]
    for n, r in v["variants"].items():
        b = r.get("build")
        if not b:
            continue
        q = b.get("quant")
        qs = (
            "—"
            if not q
            else f"{q['config']} ({q['granularity']}), {q['n_linear_quantized']}/"
            f"{q['n_linear_total']} linear"
        )
        lines.append(
            f"| `{n}` | {b.get('backend', 'onnxruntime')} | {qs} "
            f"| {_f(b.get('build_seconds'), 1)} |"
        )
    if v["variants_failed"]:
        lines += ["", "Variants that failed to build:", ""]
        lines += [f"- `{n}`: {e}" for n, e in v["variants_failed"].items()]
    lines += [
        "",
        f"INT8 calibration: {v['calibration']['n']} `{v['calibration']['split']}` frames "
        f"({v['calibration']['rule']}).",
        "",
        f"**Selection (pre-set rule): `{sel['selected']}`** — {sel['reason']}. Passing: "
        f"{', '.join(f'`{p}`' for p in sel['passing'])}.",
        "",
    ]
    return lines + _isolation_lines(v)


def _isolation_lines(r: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    if r.get("isolation"):
        lines += [f"Isolation: {r['isolation']}", ""]
    drift = r.get("fingerprint_drift")
    if drift:
        lines += [
            "Fingerprint stability (largest change of the fixed-frame top-20 scores over the "
            "variant's own sweep; 0 means the model was not disturbed): "
            + ", ".join(f"`{n}` {_f(d, 6)}" for n, d in drift.items())
            + ".",
            "",
        ]
    return lines


def _history_lines(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "### How the pipeline got here (`val_tune` runs, same rule each time)",
        "",
        "| Run | commit | selected | plane / prep / network / centroids p50 ms | e2e p99 ms "
        f"| `{BASELINE}` p99 ms | speed-up |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        st = r["stages_p50_ms"] or {}
        stages = " / ".join(_f(st.get(s)) for s in STAGES[:-1])
        lines.append(
            f"| {r['run']} | `{str(r['git_commit'])[:7]}` | `{r['selected']}` | {stages} "
            f"| {_f(r['e2e_p99_ms'])} | {_f(r['baseline_p99_ms'])} "
            f"| {_f(r['speedup_vs_baseline'])}× |"
        )
    return [*lines, ""]


def _kernel_lines(k: dict[str, Any]) -> list[str]:
    fp = k["float_parity"]
    pt = k["prep_timing"]
    lines = [
        f"## Fused Triton pre-processing on `{k['platform']}`",
        "",
        f"Parity over {k['n_frame_conditions']} `val_tune` frame-conditions. Rule: {fp['rule']}.",
        "",
        f"- normalised-input float error: {_f(fp['normalised_max_abs'], 5)} (limit 1e-3); "
        f"level-unit float error {_f(fp['levels_max_abs'], 4)}; kernel rounding consistent: "
        f"{_yes(fp['kernel_rounding_consistent'])}; uint8 pixels differing ≤ "
        f"{_f(100 * fp['u8_max_frac_differing'], 4)}%, max 1 level; **passes: "
        f"{_yes(fp['passes'])}**",
        f"- against the R2 host path: max {_f(k['u8_vs_r2_path']['max_level_diff'], 0)} level on "
        f"≤ {_f(100 * k['u8_vs_r2_path']['max_frac_pixels_differing'], 4)}% of pixels",
        "",
        "| Path | n | p50 / p95 / p99 / max ms |",
        "|---|---|---|",
    ]
    for name in ("upload", "prep_torch", "prep_triton", "prep_r2_path"):
        if name in pt:
            lines.append(f"| `{name}` | {pt[name]['n_timed']} | {_lat(pt[name])} |")
    return [*lines, ""]


def _test_lines(t: dict[str, Any]) -> list[str]:
    h4 = t["h4"]
    lines = [
        f"## `test_eval` record {t['record']} on `{t['platform']}` "
        f"(commit `{str(t['git_commit'])[:7]}`)",
        "",
        *([f"Why a further record: {t['record_reason']}.", ""] if t.get("record_reason") else []),
        f"{t['n_frames']} frames × {len(t['conditions'])} conditions; selected on `val_tune`: "
        f"`{t['selected']}`. Accuracy is against `fp32_vendor` (the R2 FP32 path).",
        "",
        "| Variant | e2e p50 / p95 / p99 / max ms | miss 10 ms | "
        + " | ".join(f"`{c}` F1 / loss / drift mm" for c in t["conditions"])
        + " |",
        "|---|---|---|" + "---|" * len(t["conditions"]),
    ]
    for n, lat in t["timing_e2e"].items():
        acc = t["accuracy_vs_fp32_vendor"].get(n, {})
        cells = " | ".join(
            (
                f"{_f(acc[c]['f1'], 3)} / {_f(acc[c]['rel_f1_loss'], 4)} / "
                f"{_f(acc[c]['drift_p95_mm'], 3)}{'' if acc[c]['passes'] else ' ✗'}"
            )
            if c in acc
            else "—"
            for c in t["conditions"]
        )
        lines.append(f"| `{n}` | {_lat(lat)} | {_f(lat['miss_rate_10ms'], 3)} | {cells} |")
    if h4:
        lines += [
            "",
            f"### H4: **{h4['verdict']}**",
            "",
            f"- selected p99 {_f(h4['p99_ms'])} ms (budget < {h4['limits']['p99_ms_lt']} ms: "
            f"{_yes(h4['p99_budget_met'])}); speed-up over `{BASELINE}` "
            f"{_f(h4['speedup_vs_bf16_eager'])}× (≥ {h4['limits']['speedup_ge']}×: "
            f"{_yes(h4['speedup_alt_met'])})",
            "- accuracy by cell: "
            + ", ".join(f"`{c}` {_yes(ok)}" for c, ok in h4["accuracy_by_cell"].items()),
        ]
    return [*lines, "", *_isolation_lines(t)]


def _test_history_lines(rows: list[dict[str, Any]]) -> list[str]:
    names = sorted({n for r in rows for n in r["static_f1"]})
    lines = [
        "### All `test_eval` records (static F1 against the ground truth, per variant)",
        "",
        "| Record | commit | one process per variant | selected | selected p99 ms "
        "| `fp32_vendor` reference F1 | " + " | ".join(f"`{n}`" for n in names) + " | H4 |",
        "|---|---|---|---|---|---|" + "---|" * len(names) + "---|",
    ]
    for r in rows:
        f1 = " | ".join(_f(r["static_f1"].get(n), 3) for n in names)
        lines.append(
            f"| {r['record']} | `{str(r['git_commit'])[:7]}` | {_yes(r['isolated'])} "
            f"| `{r['selected']}` | {_f(r['selected_p99_ms'])} | {_f(r['reference_static_f1'], 3)} "
            f"| {f1} | {r['h4_verdict'] or '—'} |"
        )
    return [*lines, ""]


def _roof_lines(roofs: list[dict[str, Any]]) -> list[str]:
    keys = sorted({k for r in roofs for k in r["timing"]})
    lines = [
        "## Roofline timing (`val_tune`, `v250_t33.3/per_row`, network forward only)",
        "",
        "| Segment | " + " | ".join(f"`{r['platform']}` p50 / p99 ms" for r in roofs) + " |",
        "|---|" + "---|" * len(roofs),
    ]
    for k in keys:
        cells = " | ".join(
            f"{_f(r['timing'][k]['p50_ms'])} / {_f(r['timing'][k]['p99_ms'])}"
            if k in r["timing"]
            else "—"
            for r in roofs
        )
        lines.append(f"| `{k}` | {cells} |")
    lines += [""]
    for r in roofs:
        bw = r["kernel_bandwidth"]
        lines.append(
            f"- `{r['platform']}` ({r['gpu_name']}): Triton prep moves ≥ "
            f"{bw['bytes_per_pixel_min']} B/px × {bw['frame_px']} px; "
            f"{_f(bw['achieved_gb_s_at_p50'], 1)} GB/s at p50"
        )
    return [*lines, ""]


def _vlm_lines(v: dict[str, Any]) -> list[str]:
    s = v["scores"]
    m = v["model"]
    lines = [
        f"## VLM crop test on `{v['platform']}` (`{v['split']}`, cell `{v['cell']}`)",
        "",
        f"Model `{m['repo']}` rev `{m['revision'][:12]}`, {m['dtype']}, {m['decoding']} decoding, "
        f"≤ {m['max_new_tokens']} new tokens; {s['n_instances']} part crops. Agreement is with "
        "the same model's answer on the static crop; scene-cluster bootstrap 95% CI.",
        "",
        "| Measure | uncorrected | corrected | corrected − uncorrected [CI] |",
        "|---|---|---|---|",
    ]
    ag = s["agreement_with_static"]
    for k in ag["corrected"]:
        lines.append(
            f"| `{k}` | {_ci(ag['uncorrected'][k])} | {_ci(ag['corrected'][k])} "
            f"| {_ci(s['corrected_minus_uncorrected'][k])} |"
        )
    lines += [
        "",
        "Count accuracy against the ground-truth number of parts in the crop: "
        + "; ".join(f"`{c}` {_ci(x)}" for c, x in s["count_accuracy_vs_gt"].items())
        + ".",
        "",
        "Unparsed answers: "
        + "; ".join(f"`{c}` count {u['count']}, blur {u['blur']}" for c, u in s["unparsed"].items())
        + ".",
        "",
        "Questions: " + "; ".join(f"`{k}`: “{q}”" for k, q in s["questions"].items()),
        "",
    ]
    return lines


def render_r3_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "<!-- generated by `uv run python -m rgbd_lab.edge.summary`; do not edit -->",
        "# R3 edge optimisation and VLM motion stress",
        "",
        f"Lockfile `rgbd-eval-v1` content `{summary['lock_content_sha256']}`; checkpoint "
        f"`{(summary['checkpoint'] or {}).get('arm')}` "
        f"(`{str((summary['checkpoint'] or {}).get('sha256'))[:12]}…`).",
        "",
    ]
    parts = (
        ("val_tune", _val_lines),
        ("kernel", _kernel_lines),
        ("test_eval", _test_lines),
        ("vlm", _vlm_lines),
    )
    for key, fn in parts:
        if summary[key]:
            lines += fn(summary[key])
        else:
            lines += [f"## `{key}`: pending", ""]
        if key == "val_tune" and len(summary.get("val_history", [])) > 1:
            lines += _history_lines(summary["val_history"])
        if key == "test_eval" and summary.get("test_history"):
            lines += _test_history_lines(summary["test_history"])
        if key == "test_eval":
            lines += _roof_lines(summary["roofline"]) if summary["roofline"] else []
    lines += ["Sources:", ""]
    lines += [f"- `{s['file']}` (sha256 `{s['sha256'][:16]}…`)" for s in summary["sources"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    art = repo / "artifacts" / "r3"
    summary = build_r3_summary(art, repo)
    (art / "r3_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    out = repo / "artifacts" / "summary"
    out.mkdir(parents=True, exist_ok=True)
    (out / "r3_edge.md").write_text(render_r3_markdown(summary), encoding="utf-8")
    print("wrote artifacts/r3/r3_summary.json and artifacts/summary/r3_edge.md")


if __name__ == "__main__":
    main()
