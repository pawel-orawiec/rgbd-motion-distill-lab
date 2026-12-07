"""Gate R4 cross-gate report, generated only from committed per-gate summary JSON.

Reads the generated per-gate summaries (``artifacts/r0/baselines_static.json``,
``artifacts/r1/r1_summary.json``, ``artifacts/r2/r2_summary.json``,
``artifacts/r3/r3_summary.json``); each of them already carries the SHA-256 of the raw evidence
it was built from. Every number used here is stored in ``artifacts/summary/summary.json`` as
``{"value", "source", "pointer"}`` (an RFC 6901 JSON pointer into the source file), and the
source files' SHA-256s are listed. Writes:

- ``artifacts/summary/summary.json``;
- ``artifacts/summary/report.md``;
- ``artifacts/summary/figures/<name>.json``: the plotted series of each figure;
- ``artifacts/summary/figures/<name>.svg``: only when matplotlib is installed (``plots`` extra).

Run: ``uv run --extra plots python -m rgbd_lab.report``. ``summary.json``, ``report.md`` and the
figure JSON are byte-deterministic; the SVGs are deterministic for one matplotlib version.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from rgbd_lab.data.bop import sha256_file

SOURCES = {
    "r0": "artifacts/r0/baselines_static.json",
    "r1": "artifacts/r1/r1_summary.json",
    "r2": "artifacts/r2/r2_summary.json",
    "r3": "artifacts/r3/r3_summary.json",
}
# Read when present: the R4 L4 spot reproducibility check and its pre-session reference.
OPTIONAL_SOURCES = {
    "r4": "artifacts/r4/spot_check.json",
    "r4ref": "artifacts/r4/spot_reference.json",
}
SPEEDS_MM_S = (100, 150, 200, 250)
TAU = "t33.3"
MODES = ("none", "frame", "per_row")
REGIMES = ("overall", "isolated", "cluttered_touching")
DEPLOYED_ARM = "student_motion_aware"
VLM_QUESTIONS = ("count", "shape", "shape_token_f1", "blur")
PREP_PATHS = ("prep_r2_path", "prep_torch", "prep_triton")
FIGURE_NAMES = (
    "fig1_centroid_vs_speed",
    "fig2_regimes",
    "fig3_accuracy_vs_latency",
    "fig4_kernel_and_roofline",
    "fig5_vlm_crops",
)
SCHEMA = "rgbd-r4-summary/v1"

Ref = dict[str, Any]


class Evidence:
    """Loads the per-gate summaries and hands out values with their source pointer."""

    def __init__(self, repo: Path, sources: dict[str, str] | None = None) -> None:
        self.repo = repo
        self.files = dict(sources or SOURCES)
        if sources is None:
            self.files.update({k: r for k, r in OPTIONAL_SOURCES.items() if (repo / r).exists()})
        self.docs: dict[str, Any] = {}
        for key, rel in self.files.items():
            path = repo / rel
            if not path.exists():
                raise FileNotFoundError(f"missing committed evidence: {rel}")
            self.docs[key] = json.loads(path.read_text())

    def get(self, key: str, *path: str | int) -> Any:
        node = self.docs[key]
        for p in path:
            node = node[p]
        return node

    def has(self, key: str, *path: str | int) -> bool:
        try:
            self.get(key, *path)
        except (KeyError, IndexError, TypeError):
            return False
        return True

    def ref(self, key: str, *path: str | int) -> Ref:
        return {
            "value": self.get(key, *path),
            "source": self.files[key],
            "pointer": "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in path),
        }

    def source_list(self) -> list[dict[str, str]]:
        return [
            {"file": rel, "sha256": sha256_file(self.repo / rel)}
            for _, rel in sorted(self.files.items())
        ]


def v(r: Ref | None) -> Any:
    """The bare value of a reference (None stays None)."""
    return None if r is None else r["value"]


def _r0_index(ev: Evidence, method: str) -> int:
    for i, m in enumerate(ev.get("r0", "methods")):
        if m["method"] == method:
            return i
    raise KeyError(f"R0 method not found: {method}")


# --------------------------------------------------------------------------- figure data


def fig1_centroid_vs_speed(ev: Evidence) -> dict[str, Any]:
    """Centroid p95 against belt speed for the deployed student (R2 test_eval)."""
    arm = ("test_eval", "arms", DEPLOYED_ARM)
    static = (*arm, "static", "centroid_vs_gt")
    vs_gt: dict[str, list[dict[str, Ref]]] = {}
    motion: dict[str, list[dict[str, Ref]]] = {}
    for mode in MODES:
        vs_gt[mode] = [
            {
                "p95_mm": ev.ref("r2", *static, "p95_mm"),
                "ucb95_mm": ev.ref("r2", *static, "p95_ucb95_mm"),
            }
        ]
        motion[mode] = []
        for s in SPEEDS_MM_S:
            cell = (*arm, "cells", f"v{s}_{TAU}", mode)
            vs_gt[mode].append(
                {
                    "p95_mm": ev.ref("r2", *cell, "centroid_vs_gt", "p95_mm"),
                    "ucb95_mm": ev.ref("r2", *cell, "centroid_vs_gt", "p95_ucb95_mm"),
                }
            )
            motion[mode].append(
                {
                    "p95_mm": ev.ref("r2", *cell, "motion_only", "p95_mm"),
                    "ucb95_mm": ev.ref("r2", *cell, "motion_only", "p95_ucb95_mm"),
                }
            )
    return {
        "title": "Centroid p95 against belt speed, deployed student, tau_dc = 33.3 ms (test_eval)",
        "arm": DEPLOYED_ARM,
        "budget_mm": 3.0,
        "speeds_vs_gt_mm_s": [0, *SPEEDS_MM_S],
        "speeds_motion_mm_s": list(SPEEDS_MM_S),
        "vs_gt": vs_gt,
        "motion_only": motion,
    }


def fig2_regimes(ev: Evidence) -> dict[str, Any]:
    """F1@0.5 by regime: depth baseline, Teacher, both students; GT-box oracle as ceiling."""
    i_depth = _r0_index(ev, "depth_geometric")
    i_teacher = _r0_index(ev, "sam2_depth_prompted")
    i_oracle = _r0_index(ev, "oracle_sam2_gt_box_prompted")
    methods: dict[str, dict[str, Ref]] = {
        "depth_geometric": {
            g: ev.ref("r0", "methods", i_depth, "groups", g, "f1_at_50") for g in REGIMES
        },
        "teacher_sam2_depth_prompted": {
            g: ev.ref("r0", "methods", i_teacher, "groups", g, "f1_at_50") for g in REGIMES
        },
    }
    for arm in ("student_static", "student_motion_aware"):
        methods[arm] = {g: ev.ref("r2", "test_eval", "static", arm, "f1_at_50", g) for g in REGIMES}
    return {
        "title": "F1@0.5 by regime, static test_eval",
        "regimes": list(REGIMES),
        "methods": methods,
        "oracle_ceiling": {
            g: ev.ref("r0", "methods", i_oracle, "groups", g, "f1_at_50") for g in REGIMES
        },
        "teacher_chosen": ev.ref("r2", "teacher_choice", "chosen"),
        "thin_n_gt": ev.ref("r0", "methods", i_depth, "groups", "thin_or_low_height", "n_gt"),
    }


def fig3_accuracy_vs_latency(ev: Evidence) -> dict[str, Any]:
    """Static F1 against L4 end-to-end p99 for every R3 variant (test_eval record)."""
    t = ("test_eval",)
    points: dict[str, dict[str, Any]] = {}
    for name in ev.get("r3", *t, "accuracy_vs_fp32_vendor"):
        cells = ev.get("r3", *t, "accuracy_vs_fp32_vendor", name)
        points[name] = {
            "p99_ms": ev.ref("r3", *t, "timing_e2e", name, "p99_ms"),
            "static_f1": ev.ref("r3", *t, "accuracy_vs_fp32_vendor", name, "v000/static", "f1"),
            "passes": {
                c: ev.ref("r3", *t, "accuracy_vs_fp32_vendor", name, c, "passes") for c in cells
            },
        }
    return {
        "title": "Static F1 against end-to-end p99 on L4, batch 1 (test_eval record)",
        "record": ev.ref("r3", *t, "record"),
        "platform": ev.ref("r3", *t, "platform"),
        "selected": ev.ref("r3", *t, "selected"),
        "baseline_p99_ms": ev.ref("r3", *t, "timing_e2e", "bf16_eager+torch_prep", "p99_ms"),
        "budget_ms": ev.ref("r3", *t, "h4", "limits", "p99_ms_lt"),
        "frame_period_ms": 33.3,
        "points": points,
    }


def fig4_kernel_and_roofline(ev: Evidence) -> dict[str, Any]:
    """Pre-processing paths (L4) and network-only p50 per variant on each roofline platform."""
    prep = {
        p: {
            "p50_ms": ev.ref("r3", "kernel", "prep_timing", p, "p50_ms"),
            "p99_ms": ev.ref("r3", "kernel", "prep_timing", p, "p99_ms"),
        }
        for p in PREP_PATHS
    }
    roofs: dict[str, dict[str, Any]] = {}
    for i, roof in enumerate(ev.get("r3", "roofline")):
        nets = {
            k.removeprefix("network_"): ev.ref("r3", "roofline", i, "timing", k, "p50_ms")
            for k in roof["timing"]
            if k.startswith("network_")
        }
        roofs[roof["platform"]] = {
            "gpu_name": ev.ref("r3", "roofline", i, "gpu_name"),
            "network_p50_ms": nets,
            "prep_triton_p50_ms": ev.ref("r3", "roofline", i, "timing", "prep_triton", "p50_ms"),
            "kernel_gb_s_at_p50": ev.ref(
                "r3", "roofline", i, "kernel_bandwidth", "achieved_gb_s_at_p50"
            ),
        }
    return {
        "title": "Fused Triton pre-processing and network-only time per platform (val_tune)",
        "prep_platform": ev.ref("r3", "kernel", "platform"),
        "prep": prep,
        "roofline": roofs,
    }


def fig5_vlm_crops(ev: Evidence) -> dict[str, Any]:
    """VLM agreement with its own static answer, uncorrected vs. per-row corrected."""
    s = ("vlm", "scores")
    agree = {
        cond: {
            q: {
                k: ev.ref("r3", *s, "agreement_with_static", cond, q, k)
                for k in ("point", "ci95_low", "ci95_high")
            }
            for q in VLM_QUESTIONS
        }
        for cond in ("uncorrected", "corrected")
    }
    diff = {
        q: {
            k: ev.ref("r3", *s, "corrected_minus_uncorrected", q, k)
            for k in ("point", "ci95_low", "ci95_high")
        }
        for q in VLM_QUESTIONS
    }
    acc = {
        c: ev.ref("r3", *s, "count_accuracy_vs_gt", c, "point")
        for c in ("static", "uncorrected", "corrected")
    }
    return {
        "title": "VLM answer agreement with the static crop, 200 mm/s (test_eval crops)",
        "model": ev.ref("r3", "vlm", "model", "repo"),
        "model_revision": ev.ref("r3", "vlm", "model", "revision"),
        "cell": ev.ref("r3", "vlm", "cell"),
        "n_instances": ev.ref("r3", *s, "n_instances"),
        "questions": list(VLM_QUESTIONS),
        "agreement": agree,
        "corrected_minus_uncorrected": diff,
        "count_accuracy_vs_gt": acc,
    }


FIGURE_BUILDERS = {
    "fig1_centroid_vs_speed": fig1_centroid_vs_speed,
    "fig2_regimes": fig2_regimes,
    "fig3_accuracy_vs_latency": fig3_accuracy_vs_latency,
    "fig4_kernel_and_roofline": fig4_kernel_and_roofline,
    "fig5_vlm_crops": fig5_vlm_crops,
}


# --------------------------------------------------------------------------- hypotheses


def hypotheses(ev: Evidence) -> dict[str, Any]:
    """H1–H4 verdicts copied from the gate records, never recomputed."""
    h1 = ("methods", "sam2_depth_prompted", "h1")
    te2 = ("test_eval",)
    te3 = ("test_eval",)
    return {
        "H1": {
            "gate": "R1",
            "statement": (
                "uncorrected motion pushes centroid p95 past 3.0 mm in every moving cell and"
                " per-row correction brings it back under 3.0 mm"
            ),
            "verdict": ev.ref("r1", *h1, "gt", "verdict"),
            "rule": ev.ref("r1", *h1, "gt", "rule"),
            "verdict_motion_only": ev.ref("r1", *h1, "motion", "verdict"),
        },
        "H2": {
            "gate": "R2",
            "statement": "the distilled (static) student closes the depth baseline's clutter gap",
            "verdict": ev.ref("r2", *te2, "h2", "verdict"),
            "rule": ev.ref("r2", *te2, "h2", "rule"),
            "touching_f1_diff": ev.ref("r2", *te2, "h2", "touching_f1_diff", "point"),
            "judged_arm": "student_static",
            "student_centroid_p95_vs_gt_mm": ev.ref(
                "r2", *te2, "static", "student_static", "centroid_vs_gt", "p95_mm"
            ),
        },
        "H3": {
            "gate": "R2",
            "statement": "motion-aware training beats static training under uncorrected motion",
            "verdict": ev.ref("r2", *te2, "h3", "verdict"),
            "rule": ev.ref("r2", *te2, "h3", "rule"),
            "f1_diff": ev.ref("r2", *te2, "h3", "none", "f1_diff", "point"),
        },
        "H4": {
            "gate": "R3",
            "statement": (
                "the optimised pipeline meets 10 ms p99 (or 2.5x) within the accuracy limits"
            ),
            "verdict": ev.ref("r3", *te3, "h4", "verdict"),
            "p99_ms": ev.ref("r3", *te3, "h4", "p99_ms"),
            "speedup": ev.ref("r3", *te3, "h4", "speedup_vs_bf16_eager"),
            "limits": ev.ref("r3", *te3, "h4", "limits"),
            "record": ev.ref("r3", *te3, "record"),
            "record_reason": ev.ref("r3", *te3, "record_reason"),
        },
    }


def reproducibility(ev: Evidence) -> dict[str, Any] | None:
    """R4 spot check against R3 val_tune run 4 (diagnostic numbers are copied, not judged)."""
    if "r4" not in ev.docs or "r4ref" not in ev.docs:
        return None
    lat = ("latency_by_stage",)
    variants = sorted(ev.get("r4", "e2e_p99"))
    return {
        "n_frames": ev.ref("r4", "n_frames"),
        "conditions": ev.ref("r4ref", "conditions"),
        "tolerances": ev.ref("r4ref", "tolerances"),
        "reproduced": ev.ref("r4", "reproduced"),
        "parts": ev.ref("r4", "parts"),
        "kernel_check_passes": ev.ref("r4", "kernel_check", "passes"),
        "drift_p95_mm": {c: ev.ref("r4", "drift", c, "spot") for c in ev.get("r4", "drift")},
        "p99": {
            var: {
                k: ev.ref("r4", "e2e_p99", var, k) for k in ("run4", "spot", "rel_change", "passes")
            }
            for var in variants
        },
        "p50": {
            var: {
                run: ev.ref("r4", *lat, run, var, "e2e", "p50")
                for run in ("run4", "spot")
                if ev.has("r4", *lat, run, var, "e2e", "p50")
            }
            for var in variants
        },
        "over_10ms": {
            var: {
                run: ev.ref("r4", *lat, run, var, "e2e_over_10ms_fraction")
                for run in ("run4", "spot")
                if ev.has("r4", *lat, run, var, "e2e_over_10ms_fraction")
            }
            for var in variants
        },
    }


def build_summary(repo: Path, sources: dict[str, str] | None = None) -> dict[str, Any]:
    ev = Evidence(repo, sources)
    figures = {name: build(ev) for name, build in FIGURE_BUILDERS.items()}
    i_depth = _r0_index(ev, "depth_geometric")
    i_amg = _r0_index(ev, "sam2_amg_depth_filter")
    headline = {
        "r0_depth_f1": ev.ref("r0", "methods", i_depth, "groups", "overall", "f1_at_50"),
        "r0_amg_f1": ev.ref("r0", "methods", i_amg, "groups", "overall", "f1_at_50"),
        "r0_platform": ev.ref("r0", "methods", i_depth, "platform"),
        "r1_platform": ev.ref("r1", "platform"),
        "r2_platform": ev.ref("r2", "test_eval", "platform"),
        "r2_student_f1": ev.ref("r2", "test_eval", "static", DEPLOYED_ARM, "f1_at_50", "overall"),
        "r2_gt_ref_f1": ev.ref(
            "r2", "test_eval", "static", "student_gt_ref", "f1_at_50", "overall"
        ),
        "r2_gt_ref_p95_mm": ev.ref(
            "r2", "test_eval", "static", "student_gt_ref", "centroid_vs_gt", "p95_mm"
        ),
        "r3_selected": ev.ref("r3", "test_eval", "selected"),
        "r3_platform": ev.ref("r3", "test_eval", "platform"),
        "r3_fingerprint_drift": ev.ref("r3", "test_eval", "fingerprint_drift"),
        "r3_test_records": ev.ref("r3", "test_history"),
        "r3_roofline_platforms": [r["platform"] for r in ev.get("r3", "roofline")],
    }
    return {
        "schema": SCHEMA,
        "lock_content_sha256": ev.ref("r3", "lock_content_sha256"),
        "hypotheses": hypotheses(ev),
        "headline": headline,
        "figures": figures,
        "reproducibility": reproducibility(ev),
        "sources": ev.source_list(),
    }


# --------------------------------------------------------------------------- markdown


def _f(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _pct(x: Any, nd: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def _hyp_lines(h: dict[str, Any]) -> list[str]:
    h2, h3, h4 = h["H2"], h["H3"], h["H4"]
    lim = v(h4["limits"])
    return [
        "| Hypothesis | Gate | Verdict | Key number |",
        "|---|---|---|---|",
        f"| H1: {h['H1']['statement']} | R1 | **{v(h['H1']['verdict_motion_only'])}** on"
        f" motion-only error (primary), **{v(h['H1']['verdict'])}** against GT |"
        f" rule: {v(h['H1']['rule'])} |",
        f"| H2: {h2['statement']} | R2 | **{v(h2['verdict'])}** |"
        f" `{h2['judged_arm']}`: touching F1 "
        f"+{_f(v(h2['touching_f1_diff']))}; centroid p95 vs GT "
        f"{_f(v(h2['student_centroid_p95_vs_gt_mm']), 1)} mm (3.0 mm target missed) |",
        f"| H3: {h3['statement']} | R2 | **{v(h3['verdict'])}** | uncorrected F1 "
        f"+{_f(v(h3['f1_diff']))}; rule: {v(h3['rule'])} |",
        f"| H4: {h4['statement']} | R3 | **{v(h4['verdict'])}** | p99 {_f(v(h4['p99_ms']), 2)} ms "
        f"(limit {lim['p99_ms_lt']} ms), {_f(v(h4['speedup']), 2)}x; test record "
        f"{v(h4['record'])} |",
    ]


def _fig1_lines(d: dict[str, Any]) -> list[str]:
    head = " | ".join(f"{s} mm/s" for s in d["speeds_vs_gt_mm_s"])
    rows = [f"| Correction | {head} |", "|---|" + "---|" * len(d["speeds_vs_gt_mm_s"])]
    for mode in MODES:
        cells = " | ".join(_f(v(p["p95_mm"]), 2) for p in d["vs_gt"][mode])
        rows.append(f"| {mode}, vs GT | {cells} |")
    for mode in MODES:
        cells = " | ".join(_f(v(p["p95_mm"]), 2) for p in d["motion_only"][mode])
        rows.append(f"| {mode}, motion only | — | {cells} |")
    return rows


def _fig2_lines(d: dict[str, Any]) -> list[str]:
    rows = ["| Method | " + " | ".join(d["regimes"]) + " |", "|---|" + "---|" * len(d["regimes"])]
    for name, groups in d["methods"].items():
        rows.append(f"| {name} | " + " | ".join(_f(v(groups[g])) for g in d["regimes"]) + " |")
    rows.append(
        "| GT-box oracle (ceiling) | "
        + " | ".join(_f(v(d["oracle_ceiling"][g])) for g in d["regimes"])
        + " |"
    )
    return rows


def _passes(p: dict[str, Any]) -> bool:
    return all(bool(v(c)) for c in p["passes"].values())


def _fig3_lines(d: dict[str, Any]) -> list[str]:
    rows = ["| Variant | e2e p99 ms | static F1 | within limits |", "|---|---|---|---|"]
    order = sorted(d["points"].items(), key=lambda kv: v(kv[1]["p99_ms"]))
    sel = v(d["selected"])
    for name, p in order:
        mark = " (selected)" if name == sel else ""
        rows.append(
            f"| `{name}`{mark} | {_f(v(p['p99_ms']), 2)} | {_f(v(p['static_f1']))} | "
            f"{'yes' if _passes(p) else 'no (missed)'} |"
        )
    rows.append(
        f"| `bf16_eager+torch_prep` (H4 baseline) | {_f(v(d['baseline_p99_ms']), 2)} | — | — |"
    )
    return rows


def _fig4_lines(d: dict[str, Any]) -> list[str]:
    rows = ["| Pre-processing (L4) | p50 ms | p99 ms |", "|---|---|---|"]
    for name, t in d["prep"].items():
        rows.append(f"| {name} | {_f(v(t['p50_ms']), 2)} | {_f(v(t['p99_ms']), 2)} |")
    plats = sorted(d["roofline"])
    variants = sorted({n for r in d["roofline"].values() for n in r["network_p50_ms"]})
    rows += ["", "| Network p50 ms | " + " | ".join(plats) + " |", "|---|" + "---|" * len(plats)]
    for n in variants:
        cells = " | ".join(_f(v(d["roofline"][p]["network_p50_ms"].get(n)), 2) for p in plats)
        rows.append(f"| `{n}` | {cells} |")
    cells = " | ".join(_f(v(d["roofline"][p]["kernel_gb_s_at_p50"]), 1) for p in plats)
    rows.append(f"| Triton kernel GB/s at p50 | {cells} |")
    return rows


def _fig5_lines(d: dict[str, Any]) -> list[str]:
    rows = ["| Question | uncorrected | corrected | difference [CI95] |", "|---|---|---|---|"]
    for q in d["questions"]:
        df = d["corrected_minus_uncorrected"][q]
        rows.append(
            f"| {q} | {_f(v(d['agreement']['uncorrected'][q]['point']))} | "
            f"{_f(v(d['agreement']['corrected'][q]['point']))} | {v(df['point']):+.3f} "
            f"[{_f(v(df['ci95_low']))}, {_f(v(df['ci95_high']))}] |"
        )
    acc = d["count_accuracy_vs_gt"]
    rows.append("")
    rows.append(
        "Count accuracy against ground truth: "
        + ", ".join(f"{c} {_f(v(acc[c]))}" for c in ("static", "uncorrected", "corrected"))
        + "."
    )
    return rows


def _repro_lines(r: dict[str, Any] | None, selected: str, h4: dict[str, Any]) -> list[str]:
    if r is None:
        return []
    tol = v(r["tolerances"])
    yes = {True: "yes", False: "**no**"}
    out = [
        "## 6. Reproducibility on a second L4 VM (R4)",
        "",
        f"A new Colab L4 session re-ran `fp32_vendor` and `{selected}` on all"
        f" {v(r['n_frames'])} `val_tune` frames in {len(v(r['conditions']))} cells, each variant"
        " in its own CUDA process, and compared them with R3's run 4 using tolerances committed"
        " before the session.",
        "",
        "| Variant | p50 run 4 / spot (ms) | p99 run 4 (ms) | p99 spot (ms) | change |"
        f" within ±{_pct(tol['e2e_p99_rel'], 0)} | frames > 10 ms, run 4 / spot |",
        "|---|---|---|---|---|---|---|",
    ]
    for var, p in r["p99"].items():
        p50, o10 = r["p50"].get(var, {}), r["over_10ms"].get(var, {})
        p50s = " / ".join(f"{v(p50[k]):.2f}" for k in ("run4", "spot") if k in p50) or "—"
        o10s = " / ".join(_pct(v(o10[k])) for k in ("run4", "spot") if k in o10) or "—"
        name = f"`{var}` (selected)" if var == selected else f"`{var}`"
        out.append(
            f"| {name} | {p50s} | {v(p['run4']):.2f} | {v(p['spot']):.2f} |"
            f" {v(p['rel_change']) * 100:+.1f}% | {yes[bool(v(p['passes']))]} | {o10s} |"
        )
    parts = v(r["parts"])
    drift = max(v(x) for x in r["drift_p95_mm"].values())
    out += [
        "",
        f"- Mask F1 within ±{tol['f1_abs']} in every cell: {yes[bool(parts['f1'])]}.",
        f"- `{selected}` vs. `fp32_vendor` drift p95 < {tol['drift_p95_mm_lt']} mm in every cell:"
        f" {yes[bool(parts['drift'])]} (largest {drift:.3f} mm).",
        "- Paired Triton vs. PyTorch pre-processing check (same network, frames and cells):"
        f" {'passes' if v(r['kernel_check_passes']) else '**fails**'}.",
        f"- Reproduced within every tolerance: {yes[bool(v(r['reproduced']))]}.",
        "",
        "Accuracy reproduces; latency moves between VMs, most at the tail. H4 is judged on test"
        f" record {v(h4['record'])} (p99 {v(h4['p99_ms']):.2f} ms against"
        f" {v(h4['limits'])['p99_ms_lt']:.1f} ms) and stays as recorded, but its margin is"
        " smaller than the VM-to-VM p99 change measured here, so the 10 ms result should not be"
        " assumed on"
        " other hardware without measuring it there.",
        "",
    ]
    return out


def render_report(s: dict[str, Any]) -> str:
    h, hd, fg = s["hypotheses"], s["headline"], s["figures"]
    f1, f2, f3, f4 = (fg[n] for n in FIGURE_NAMES[:4])
    f5 = fg["fig5_vlm_crops"]
    roof_plats = hd["r3_roofline_platforms"]
    roof_note = (
        "both platforms"
        if len(roof_plats) > 1
        else f"{', '.join(roof_plats)} only; the second platform is pending"
    )
    out = [
        "# rgbd-motion-distill-lab: cross-gate report (R0–R3)",
        "",
        "Generated by `uv run --extra plots python -m rgbd_lab.report` from the committed per-gate",
        "summaries listed at the end. Every number below is stored with its source file and JSON",
        "pointer in [`summary.json`](summary.json). Do not edit this file by hand.",
        "",
        "## What was built",
        "",
        "- **R0**: T-LESS frozen as `rgbd-eval-v1` (scene-disjoint splits), an analytic"
        f" rolling-shutter simulator, and static baselines on `{v(hd['r0_platform'])}`:"
        " depth-geometric F1@0.5"
        f" {_f(v(hd['r0_depth_f1']))}, SAM 2.1 AMG + depth filter {_f(v(hd['r0_amg_f1']))}.",
        f"- **R1**: motion stress over 0–250 mm/s on `{v(hd['r1_platform'])}`; per-row correction"
        " removes most motion-induced centroid shift.",
        f"- **R2**: RF-DETR-Seg Nano students (RGB + height) distilled from the"
        f" `{v(f2['teacher_chosen'])}` Teacher on `{v(hd['r2_platform'])}`; the motion-aware"
        f" student scores F1@0.5 {_f(v(hd['r2_student_f1']))}. A GT-labelled reference reaches"
        f" {_f(v(hd['r2_gt_ref_f1']))} / {_f(v(hd['r2_gt_ref_p95_mm']), 1)} mm, the label ceiling.",
        f"- **R3**: `{v(hd['r3_selected'])}` with a fused Triton pre-processing kernel, selected on"
        f" `val_tune` and recorded on `test_eval` on `{v(hd['r3_platform'])}`, one CUDA process per"
        f" variant; largest fingerprint change over any variant's sweep"
        f" {max(v(hd['r3_fingerprint_drift']).values())}.",
        "",
        "## Hypotheses",
        "",
        *_hyp_lines(h),
        "",
        "## 1. Centroid error against belt speed",
        "",
        "![Centroid p95 against belt speed](figures/fig1_centroid_vs_speed.svg)",
        "",
        f"Deployed student `{f1['arm']}`, depth-vs-colour offset 33.3 ms, p95 in mm. Against ground"
        " truth every point stays far above the 3.0 mm target (missed): the error is set by the"
        " label and mask quality, not by motion. The motion-only error (shift against the same"
        " model's static output) shows what correction removes.",
        "",
        *_fig1_lines(f1),
        "",
        "## 2. Regimes",
        "",
        "![F1 by regime](figures/fig2_regimes.svg)",
        "",
        *_fig2_lines(f2),
        "",
        f"The thin / low-height regime has {v(f2['thin_n_gt'])} ground-truth instance(s) in"
        " `test_eval`, too few to score; it is reported as empty (missed), not as a result.",
        "",
        "## 3. Accuracy against latency",
        "",
        "![Accuracy against latency](figures/fig3_accuracy_vs_latency.svg)",
        "",
        f"Test record {v(f3['record'])} on `{v(f3['platform'])}`, batch 1, end to end from the"
        " uploaded frame to centroids on the host. 'Within limits' means every scored cell"
        " meets relative F1 loss < 1.5% and drift p95 < 0.3 mm against `fp32_vendor`."
        " `int8_qdq_onnx` is an accuracy record for TensorRT; its ONNX Runtime timing is not an"
        " edge number.",
        "",
        *_fig3_lines(f3),
        "",
        "## 4. Fused kernel and roofline",
        "",
        "![Kernel and roofline](figures/fig4_kernel_and_roofline.svg)",
        "",
        f"Roofline on `val_tune`: {roof_note}. The L4 roofline was timed with every model in one"
        " process, before the isolation fix (ADR-0004 §4); end-to-end figures above are isolated.",
        "",
        *_fig4_lines(f4),
        "",
        "## 5. VLM crops under motion",
        "",
        "![VLM agreement](figures/fig5_vlm_crops.svg)",
        "",
        f"`{v(f5['model'])}` (revision `{v(f5['model_revision'])[:12]}`),"
        f" {v(f5['n_instances'])} crops in `{v(f5['cell'])}`; agreement with"
        " the same model's answer on the static crop. The test measures stability under motion,"
        " not semantic accuracy.",
        "",
        *_fig5_lines(f5),
        "",
        *_repro_lines(s.get("reproducibility"), v(hd["r3_selected"]), h["H4"]),
        "## Known limitations",
        "",
        "- RF-DETR predictors built in one CUDA process changed each other's outputs (ADR-0004 §4);"
        " every R3 record used here runs one variant per process. The first `test_eval` record of"
        " R3 rested on a damaged reference and is kept only as history.",
        "- The 3.0 mm centroid target against ground truth is missed by every learned method; the"
        " GT-labelled reference shows the ceiling of the label source.",
        "- The R3 latency margin is small (see H4); the RANSAC plane fit and robust centroids"
        " take most of the time outside the network.",
        "",
        "## Sources",
        "",
        "| File | SHA-256 |",
        "|---|---|",
        *(f"| `{x['file']}` | `{x['sha256']}` |" for x in s["sources"]),
        "",
    ]
    return "\n".join(out)


# --------------------------------------------------------------------------- SVG figures

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
MISSED = "#ec4647"
CLUSTER_PREFIXES = ("fp8_", "int8_ptq")


def render_figures(figs: dict[str, dict[str, Any]], out: Path) -> list[Path]:
    """Draw the five figures as SVG (needs matplotlib, ``plots`` extra)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "svg.hashsalt": "rgbd-r4",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT2,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(fig: Any, name: str) -> None:
        p = out / f"{name}.svg"
        fig.savefig(p, format="svg", metadata={"Date": None}, bbox_inches="tight")
        plt.close(fig)
        written.append(p)

    # 1 — centroid p95 vs speed
    d = figs["fig1_centroid_vs_speed"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, key, xs, title in (
        (axes[0], "vs_gt", d["speeds_vs_gt_mm_s"], "(a) against ground truth"),
        (
            axes[1],
            "motion_only",
            d["speeds_motion_mm_s"],
            "(b) motion only (vs. own static output)",
        ),
    ):
        for i, mode in enumerate(MODES):
            ys = [v(p["p95_mm"]) for p in d[key][mode]]
            ucb = [v(p["ucb95_mm"]) for p in d[key][mode]]
            err = [[0] * len(ys), [u - y for u, y in zip(ucb, ys, strict=True)]]
            ax.errorbar(xs, ys, yerr=err, color=SERIES[i], marker="o", ms=5, capsize=3, label=mode)
        ax.axhline(d["budget_mm"], color=MISSED, lw=1, ls="--")
        ax.annotate(
            "3.0 mm target",
            (xs[0], d["budget_mm"]),
            xytext=(2, 3),
            textcoords="offset points",
            color=TEXT2,
            fontsize=8,
        )
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("belt speed (mm/s)")
        ax.set_ylabel("centroid p95 (mm), bar to UCB95")
        ax.set_ylim(bottom=0)
    worst = min(v(p["p95_mm"]) for m in MODES for p in d["vs_gt"][m])
    if worst > d["budget_mm"]:
        axes[0].text(
            0.02,
            0.06,
            "missed: every point above 3.0 mm",
            transform=axes[0].transAxes,
            color=TEXT,
            fontsize=8,
        )
    axes[1].legend(title="correction", loc="upper left")
    fig.suptitle(d["title"], x=0.01, ha="left", fontsize=10)
    save(fig, "fig1_centroid_vs_speed")

    # 2 — regimes
    d = figs["fig2_regimes"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    names = list(d["methods"])
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        xs = [j + (i - (len(names) - 1) / 2) * width for j in range(len(d["regimes"]))]
        ys = [v(d["methods"][name][g]) for g in d["regimes"]]
        ax.bar(xs, ys, width * 0.92, color=SERIES[i], label=name)
    for j, g in enumerate(d["regimes"]):
        y = v(d["oracle_ceiling"][g])
        ax.hlines(y, j - 0.42, j + 0.42, color=TEXT, lw=1, ls=":")
    ax.plot([], [], color=TEXT, lw=1, ls=":", label="GT-box oracle (ceiling)")
    ax.set_xticks(range(len(d["regimes"])), d["regimes"])
    ax.set_ylabel("F1@0.5")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax.text(
        0.0,
        -0.18,
        f"thin / low-height: {v(d['thin_n_gt'])} GT instance(s), not scored (missed)",
        transform=ax.transAxes,
        color=TEXT2,
        fontsize=8,
    )
    ax.set_title(d["title"], loc="left", fontsize=10)
    save(fig, "fig2_regimes")

    # 3 — accuracy vs latency
    d = figs["fig3_accuracy_vs_latency"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    sel = v(d["selected"])
    cluster = {n: p for n, p in d["points"].items() if n.startswith(CLUSTER_PREFIXES)}
    for name, p in d["points"].items():
        x, y, ok = v(p["p99_ms"]), v(p["static_f1"]), _passes(p)
        ax.scatter(
            x,
            y,
            s=70 if name == sel else 36,
            marker="o" if ok else "X",
            color=SERIES[0] if ok else MISSED,
            edgecolor="white",
            linewidth=1,
            zorder=3,
        )
        if name in cluster:
            continue
        label = f"{name} (selected)" if name == sel else (name if ok else f"{name} (missed)")
        ax.annotate(
            label,
            (x, y),
            xytext=(0, -8),
            textcoords="offset points",
            fontsize=7,
            color=TEXT,
            rotation=90,
            ha="center",
            va="top",
        )
    if cluster:
        cx = min(v(p["p99_ms"]) for p in cluster.values())
        cy = max(v(p["static_f1"]) for p in cluster.values())
        ax.annotate(
            f"FP8 / INT8 PTQ ({len(cluster)} variants)",
            (cx, cy - 0.002),
            xytext=(0, -8),
            textcoords="offset points",
            fontsize=7,
            color=TEXT,
            rotation=90,
            ha="center",
            va="top",
        )
    for xline, lab in (
        (v(d["budget_ms"]), "10 ms budget"),
        (d["frame_period_ms"], "33.3 ms (30 Hz)"),
    ):
        ax.axvline(xline, color=TEXT2, lw=1, ls="--")
        ax.annotate(
            lab,
            (xline, 0),
            xycoords=("data", "axes fraction"),
            xytext=(3, 4),
            textcoords="offset points",
            fontsize=8,
            color=TEXT2,
        )
    ax.scatter([], [], marker="o", color=SERIES[0], label="within accuracy limits")
    ax.scatter([], [], marker="X", color=MISSED, label="misses a limit")
    ys = [v(p["static_f1"]) for p in d["points"].values()]
    ax.set_ylim(min(0.83, min(ys) - 0.05), max(0.90, max(ys) + 0.01))
    ax.set_xlabel("end-to-end p99 (ms), L4, batch 1")
    ax.set_ylabel("static F1@0.5")
    ax.set_xlim(0, 36)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(d["title"], loc="left", fontsize=10)
    save(fig, "fig3_accuracy_vs_latency")

    # 4 — kernel and roofline
    d = figs["fig4_kernel_and_roofline"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), gridspec_kw={"width_ratios": [1, 2.2]})
    ax = axes[0]
    labels = list(d["prep"])
    ys = [v(d["prep"][n]["p50_ms"]) for n in labels]
    ax.bar(range(len(labels)), ys, 0.6, color=SERIES[0])
    for j, y in enumerate(ys):
        ax.annotate(
            f"{y:.2f}", (j, y), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8
        )
    ax.set_xticks(range(len(labels)), [n.removeprefix("prep_") for n in labels])
    ax.set_ylabel("p50 ms")
    ax.set_title(f"(a) pre-processing, {v(d['prep_platform'])}", loc="left", fontsize=9)
    ax = axes[1]
    plats = sorted(d["roofline"])
    variants = sorted({n for r in d["roofline"].values() for n in r["network_p50_ms"]})
    w = 0.8 / max(1, len(plats))
    for i, plat in enumerate(plats):
        xs = [j + (i - (len(plats) - 1) / 2) * w for j in range(len(variants))]
        ys = [v(d["roofline"][plat]["network_p50_ms"].get(n)) or 0.0 for n in variants]
        ax.bar(xs, ys, w * 0.92, color=SERIES[i], label=plat)
        for x, n in zip(xs, variants, strict=True):
            if n not in d["roofline"][plat]["network_p50_ms"]:  # variant not built there
                ax.annotate(
                    "n/a",
                    (x, 0),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=TEXT2,
                    rotation=90,
                )
    ax.set_xticks(range(len(variants)), variants, rotation=30, ha="right")
    ax.set_ylabel("network-only p50 ms")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("(b) network only, per platform", loc="left", fontsize=9)
    fig.suptitle(d["title"], x=0.01, ha="left", fontsize=10)
    save(fig, "fig4_kernel_and_roofline")

    # 5 — VLM
    d = figs["fig5_vlm_crops"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    qs = d["questions"]
    for i, cond in enumerate(("uncorrected", "corrected")):
        xs = [j + (i - 0.5) * 0.36 for j in range(len(qs))]
        pts = [d["agreement"][cond][q] for q in qs]
        ys = [v(p["point"]) for p in pts]
        err = [
            [y - v(p["ci95_low"]) for y, p in zip(ys, pts, strict=True)],
            [v(p["ci95_high"]) - y for y, p in zip(ys, pts, strict=True)],
        ]
        ax.bar(xs, ys, 0.33, color=SERIES[i], label=cond)
        ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    ax.set_xticks(range(len(qs)), qs)
    ax.set_ylabel("agreement with static answer (CI95)")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax.set_title(d["title"], loc="left", fontsize=10)
    save(fig, "fig5_vlm_crops")
    return written


# --------------------------------------------------------------------------- entry point


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_all(repo: Path, figures_svg: bool = True) -> dict[str, Any]:
    summary = build_summary(repo)
    out = repo / "artifacts" / "summary"
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(_dump(summary))
    (out / "report.md").write_text(render_report(summary))
    for name, data in summary["figures"].items():
        (figdir / f"{name}.json").write_text(_dump(data))
    if figures_svg:
        try:
            render_figures(summary["figures"], figdir)
        except ImportError:
            print("matplotlib not installed: SVGs not redrawn (use --extra plots)", file=sys.stderr)
    return summary


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    write_all(repo, figures_svg="--no-svg" not in sys.argv)
    print("wrote artifacts/summary/summary.json, report.md, figures/")


if __name__ == "__main__":
    main()
