"""CPU tests of the R4 cross-gate report generator on synthetic per-gate summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rgbd_lab import report
from rgbd_lab.report import SOURCES, build_summary, render_report, write_all

CELLS_R3 = ("v000/static", "v200_t33.3/per_row", "v250_t33.3/per_row")


def _p95(x: float) -> dict[str, Any]:
    return {"p95_mm": x, "p95_ucb95_mm": x + 0.5}


def _r0() -> dict[str, Any]:
    def method(name: str, f1: float) -> dict[str, Any]:
        groups: dict[str, dict[str, Any]] = {
            g: {"n_gt": 10, "f1_at_50": f1} for g in ("overall", "isolated", "cluttered_touching")
        }
        groups["thin_or_low_height"] = {"n_gt": 1, "f1_at_50": None}
        return {"method": name, "platform": "colab_a100_sm80", "groups": groups}

    return {
        "methods": [
            method("depth_geometric", 0.70),
            method("sam2_amg_depth_filter", 0.85),
            method("sam2_depth_prompted", 0.75),
            method("oracle_sam2_gt_box_prompted", 0.99),
        ]
    }


def _r1() -> dict[str, Any]:
    h = {"verdict": "falsified", "rule": "synthetic rule H1"}
    return {
        "platform": "colab_l4_sm89",
        "methods": {"sam2_depth_prompted": {"h1": {"gt": dict(h), "motion": dict(h)}}},
    }


def _r2() -> dict[str, Any]:
    cells = {
        f"v{s}_t33.3": {
            m: {"centroid_vs_gt": _p95(18.0), "motion_only": _p95(1.0 + s / 100)}
            for m in ("none", "frame", "per_row")
        }
        for s in (100, 150, 200, 250)
    }
    static = {
        arm: {
            "f1_at_50": {"overall": f1, "isolated": f1 + 0.05, "cluttered_touching": f1 - 0.01},
            "centroid_vs_gt": _p95(16.0),
        }
        for arm, f1 in (
            ("student_static", 0.86),
            ("student_motion_aware", 0.88),
            ("student_gt_ref", 0.96),
        )
    }
    return {
        "teacher_choice": {"chosen": "sam2_depth_prompted"},
        "test_eval": {
            "platform": "colab_l4_sm89",
            "static": static,
            "arms": {
                "student_motion_aware": {"static": {"centroid_vs_gt": _p95(18.1)}, "cells": cells}
            },
            "h2": {
                "verdict": "supported",
                "rule": "synthetic rule H2",
                "touching_f1_diff": {"point": 0.18},
            },
            "h3": {
                "verdict": "falsified",
                "rule": "synthetic rule H3",
                "none": {"f1_diff": {"point": 0.02}},
            },
        },
    }


def _r3(platforms: tuple[str, ...] = ("colab_l4_sm89",)) -> dict[str, Any]:
    variants = {
        "fp32_vendor": (11.0, True),
        "bf16_compile": (9.5, True),
        "int8_qdq_onnx": (20.0, False),
    }
    timing = {n: {"p99_ms": p99} for n, (p99, _) in variants.items()}
    timing["bf16_eager+torch_prep"] = {"p99_ms": 29.0}
    acc = {
        n: {c: {"f1": 0.885, "passes": ok or c != CELLS_R3[0]} for c in CELLS_R3}
        for n, (_, ok) in variants.items()
    }
    q = {"point": 0.8, "ci95_low": 0.7, "ci95_high": 0.9}
    roof = [
        {
            "platform": p,
            "gpu_name": p.upper(),
            "timing": {
                "prep_triton": {"p50_ms": 0.6},
                "network_bf16_compile": {"p50_ms": 3.0},
                "network_fp32_vendor": {"p50_ms": 4.5},
            },
            "kernel_bandwidth": {"achieved_gb_s_at_p50": 6.0},
        }
        for p in platforms
    ]
    return {
        "lock_content_sha256": "ab" * 32,
        "kernel": {
            "platform": "colab_l4_sm89",
            "prep_timing": {p: {"p50_ms": 1.0, "p99_ms": 2.0} for p in report.PREP_PATHS},
        },
        "test_eval": {
            "platform": "colab_l4_sm89",
            "selected": "bf16_compile",
            "record": 2,
            "record_reason": "synthetic second record",
            "timing_e2e": timing,
            "accuracy_vs_fp32_vendor": acc,
            "fingerprint_drift": {n: 0.0 for n in variants},
            "h4": {
                "verdict": "met",
                "p99_ms": 9.5,
                "speedup_vs_bf16_eager": 3.05,
                "limits": {"p99_ms_lt": 10.0, "rel_f1_loss_lt": 0.015},
            },
        },
        "test_history": [{"record": "record1"}, {"record": "record2"}],
        "roofline": roof,
        "vlm": {
            "model": {"repo": "org/model", "revision": "0123456789abcdef"},
            "cell": "v200_t33.3",
            "scores": {
                "n_instances": 10,
                "agreement_with_static": {
                    c: {k: dict(q) for k in report.VLM_QUESTIONS}
                    for c in ("uncorrected", "corrected")
                },
                "corrected_minus_uncorrected": {
                    k: {"point": 0.1, "ci95_low": 0.05, "ci95_high": 0.15}
                    for k in report.VLM_QUESTIONS
                },
                "count_accuracy_vs_gt": {
                    c: {"point": 0.4} for c in ("static", "uncorrected", "corrected")
                },
            },
        },
    }


def _repo(tmp_path: Path, r3: dict[str, Any] | None = None) -> Path:
    docs = {"r0": _r0(), "r1": _r1(), "r2": _r2(), "r3": r3 or _r3()}
    for key, rel in SOURCES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(docs[key]))
    return tmp_path


def _walk_refs(node: Any) -> list[dict[str, Any]]:
    if isinstance(node, dict):
        if set(node) == {"value", "source", "pointer"}:
            return [node]
        return [r for x in node.values() for r in _walk_refs(x)]
    if isinstance(node, list):
        return [r for x in node for r in _walk_refs(x)]
    return []


def test_every_ref_resolves_to_its_source(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    s = build_summary(repo)
    refs = _walk_refs(s)
    assert len(refs) > 50
    for r in refs:
        node: Any = json.loads((repo / r["source"]).read_text())
        for raw in r["pointer"].split("/")[1:]:
            part = raw.replace("~1", "/").replace("~0", "~")
            node = node[int(part)] if isinstance(node, list) else node[part]
        assert node == r["value"]
    assert {x["file"] for x in s["sources"]} == set(SOURCES.values())


def test_verdicts_are_copied_not_recomputed(tmp_path: Path) -> None:
    r3 = _r3()
    r3["test_eval"]["h4"]["verdict"] = "missed"  # p99 9.5 < 10 would "meet"; the record wins
    s = build_summary(_repo(tmp_path, r3))
    h = s["hypotheses"]
    assert [h[k]["verdict"]["value"] for k in ("H1", "H2", "H3", "H4")] == [
        "falsified",
        "supported",
        "falsified",
        "missed",
    ]
    md = render_report(s)
    assert "**missed**" in md and "**supported**" in md
    assert "`student_static`" in md  # H2 is judged on the static student


def test_missed_limits_are_marked(tmp_path: Path) -> None:
    md = render_report(build_summary(_repo(tmp_path)))
    assert "| `int8_qdq_onnx` | 20.00 | 0.885 | no (missed) |" in md
    assert "`bf16_compile` (selected)" in md
    assert "1 ground-truth instance(s)" in md
    assert "second platform is pending" in md


def test_second_roofline_platform_appears(tmp_path: Path) -> None:
    repo = _repo(tmp_path, _r3(("colab_l4_sm89", "colab_a100_sm80")))
    s = build_summary(repo)
    assert sorted(s["figures"]["fig4_kernel_and_roofline"]["roofline"]) == [
        "colab_a100_sm80",
        "colab_l4_sm89",
    ]
    assert "both platforms" in render_report(s)


def test_output_is_deterministic(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    write_all(repo, figures_svg=False)
    out = repo / "artifacts" / "summary"
    first = {p.name: p.read_bytes() for p in [out / "summary.json", out / "report.md"]}
    write_all(repo, figures_svg=False)
    assert first == {p.name: p.read_bytes() for p in [out / "summary.json", out / "report.md"]}
    assert sorted(p.name for p in (out / "figures").glob("*.json")) == sorted(
        f"{n}.json" for n in report.FIGURE_NAMES
    )


def test_missing_evidence_is_an_error(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / SOURCES["r2"]).unlink()
    with pytest.raises(FileNotFoundError, match="r2_summary"):
        build_summary(repo)


def test_svg_figures_are_deterministic(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    repo = _repo(tmp_path)
    s = build_summary(repo)
    a = report.render_figures(s["figures"], tmp_path / "a")
    b = report.render_figures(s["figures"], tmp_path / "b")
    assert [p.name for p in a] == [f"{n}.svg" for n in report.FIGURE_NAMES]
    assert all(x.read_bytes() == y.read_bytes() for x, y in zip(a, b, strict=True))


def _spot(repo: Path) -> None:
    conds = list(CELLS_R3)
    ref = {
        "conditions": conds,
        "tolerances": {"f1_abs": 0.005, "drift_p95_mm_lt": 0.3, "e2e_p99_rel": 0.1},
    }
    lat = {
        run: {
            var: {"e2e": {"p50": p50}, "e2e_over_10ms_fraction": frac}
            for var, p50, frac in (("bf16_compile", 8.7, 0.004), ("fp32_vendor", 10.3, 1.0))
        }
        for run in ("run4", "spot")
    }
    chk = {
        "n_frames": 324,
        "reproduced": False,
        "parts": {"f1": True, "drift": True, "e2e_p99": False, "rule1_timed_frames": True},
        "kernel_check": {"passes": True},
        "drift": {c: {"spot": 0.05, "passes": True} for c in conds},
        "e2e_p99": {
            "bf16_compile": {"run4": 9.56, "spot": 10.48, "rel_change": 0.097, "passes": True},
            "fp32_vendor": {"run4": 11.16, "spot": 12.37, "rel_change": 0.109, "passes": False},
        },
        "latency_by_stage": lat,
    }
    for rel, doc in ((report.OPTIONAL_SOURCES["r4"], chk), (report.OPTIONAL_SOURCES["r4ref"], ref)):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(json.dumps(doc))


def test_reproducibility_section_when_spot_check_exists(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    assert build_summary(repo)["reproducibility"] is None
    assert "## 6. Reproducibility" not in render_report(build_summary(repo))
    _spot(repo)
    s = build_summary(repo)
    refs = _walk_refs(s["reproducibility"])
    assert refs and all(r["source"].startswith("artifacts/r4/") for r in refs)
    md = render_report(s)
    assert "| `fp32_vendor` | 10.30 / 10.30 | 11.16 | 12.37 | +10.9% | **no** |" in md
    assert "Reproduced within every tolerance: **no**." in md
