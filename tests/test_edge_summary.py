"""R3 summary generator on synthetic evidence (CPU only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rgbd_lab.edge.selection import h4_verdict
from rgbd_lab.edge.summary import STAGES, build_r3_summary, render_r3_markdown

PROV = {"platform": "colab_l4_sm89", "gpu_name": "NVIDIA L4", "git_commit": "b" * 40}
CONDS = ["v000/static", "v200_t33.3/per_row"]


def _lat(p99: float) -> dict[str, Any]:
    return {
        "n_timed": 10,
        "p50_ms": p99 / 2,
        "p95_ms": p99 * 0.9,
        "p99_ms": p99,
        "max_ms": p99 + 1,
        "miss_rate_33ms": 0.0,
        "miss_rate_10ms": float(p99 >= 10),
    }


def _chk(loss: float, drift: float) -> dict[str, Any]:
    return {
        "f1_variant": 0.9 * (1 - loss),
        "f1_reference": 0.9,
        "rel_f1_loss": loss,
        "centroid_drift_p95_mm": drift,
        "passes": loss < 0.015 and drift < 0.3,
    }


def _write(d: Path, name: str, rec: dict[str, Any]) -> None:
    (d / name).write_text(json.dumps(rec))


def _evidence(d: Path) -> None:
    names = {"fp32_vendor": (12.0, 0.0), "bf16_compile": (9.0, 0.001), "int8_ptq": (7.0, 0.5)}
    timing = {n: {s: _lat(p) for s in STAGES} for n, (p, _) in names.items()}
    timing["bf16_eager+torch_prep"] = {s: _lat(30.0) for s in STAGES}
    acc = {
        n: {r: {c: _chk(loss, 0.05) for c in CONDS} for r in ("fp32_vendor", "bf16_eager")}
        for n, (_, loss) in names.items()
    }
    _write(
        d,
        "variants_val.json",
        {
            "provenance": PROV,
            "lock_content_sha256": "c" * 64,
            "checkpoint": {"arm": "student_motion_aware", "sha256": "d" * 64},
            "n_frames": 3,
            "conditions": CONDS,
            "calibration": {"n": 4, "split": "train_distill", "rule": "hash order"},
            "variants_failed": {"fp8_l4": "AssertionError"},
            "variants": {
                "fp32_vendor": {"backend": "cudagraph", "build_seconds": 9.0},
                "int8_ptq": {
                    "backend": "inductor",
                    "build_seconds": 8.0,
                    "quant": {
                        "config": "Int8",
                        "granularity": "PerRow",
                        "n_linear_quantized": 2,
                        "n_linear_total": 3,
                    },
                },
            },
            "numeric_parity_vs_fp32_eager": {
                "bf16_compile": {
                    "top_scores_max": 0.1,
                    "boxes_max": 0.2,
                    "boxes_mean": 0.01,
                    "logits_max": 1.0,
                    "logits_mean": 0.1,
                    "mask_logits_max": 9.0,
                    "mask_logits_mean": 0.5,
                }
            },
            "accuracy": acc,
            "timing": timing,
            "candidates": {n: {"passes": loss < 0.015} for n, (_, loss) in names.items()},
            "not_selectable": {},
            "selection": {
                "selected": "bf16_compile",
                "reason": "fastest passing",
                "passing": ["bf16_compile", "fp32_vendor"],
            },
            "peak_vram_gib": 0.7,
        },
    )
    fp = {
        "rule": "r",
        "normalised_max_abs": 5e-4,
        "levels_max_abs": 0.03,
        "kernel_rounding_consistent": True,
        "u8_max_frac_differing": 1e-4,
        "passes": True,
    }
    _write(
        d,
        "kernel_parity.json",
        {
            "provenance": PROV,
            "n_frame_conditions": 6,
            "vs_torch_reference": {
                "max_level_diff": 1.0,
                "max_frac_pixels_differing": 1e-4,
                "float_parity": fp,
            },
            "vs_r2_path": {"max_level_diff": 1.0, "max_frac_pixels_differing": 2e-4},
            "prep_timing": {"prep_triton": _lat(0.8), "prep_torch": _lat(3.5)},
        },
    )
    h4 = h4_verdict(9.0, 30.0, {c: _chk(0.001, 0.05) for c in CONDS})
    _write(
        d,
        "variants_test.json",
        {
            "provenance": PROV,
            "selected": "bf16_compile",
            "n_frames": 3,
            "conditions": CONDS,
            "variants_failed": {},
            "timing_e2e": {"bf16_compile": _lat(9.0), "bf16_eager+torch_prep": _lat(30.0)},
            "accuracy_vs_fp32_vendor": {"bf16_compile": {c: _chk(0.001, 0.05) for c in CONDS}},
            "h4": h4,
            "peak_vram_gib": 0.7,
        },
    )
    for plat in ("colab_l4_sm89", "colab_a100_sm80"):
        _write(
            d,
            f"roofline_{plat}.json",
            {
                "provenance": {**PROV, "platform": plat},
                "condition": "v250_t33.3/per_row",
                "n_frames": 30,
                "timing": {"prep_triton": _lat(0.5), "network_bf16_compile": _lat(4.0)},
                "kernel_bandwidth": {
                    "bytes_per_pixel_min": 11,
                    "frame_px": 100,
                    "achieved_gb_s_at_p50": 200.0,
                },
                "variants_failed": {},
            },
        )
    ci = {"point": 0.8, "ci95_low": 0.7, "ci95_high": 0.9}
    _write(
        d,
        "vlm_crops.json",
        {
            "provenance": PROV,
            "model": {
                "repo": "Qwen/Qwen3-VL-2B-Instruct",
                "revision": "8" * 40,
                "dtype": "bfloat16",
                "decoding": "greedy",
                "max_new_tokens": 16,
            },
            "split": "test_eval",
            "cell": "v200_t33.3",
            "sampling": {},
            "scores": {
                "n_instances": 2,
                "questions": {"count": "How many?", "shape": "Shape?"},
                "agreement_with_static": {
                    "uncorrected": {"count": ci, "shape_token_f1": ci},
                    "corrected": {"count": ci, "shape_token_f1": ci},
                },
                "corrected_minus_uncorrected": {"count": ci, "shape_token_f1": ci},
                "count_accuracy_vs_gt": {"static": ci, "uncorrected": ci, "corrected": ci},
                "unparsed": {"static": {"count": 0, "blur": 1}},
            },
        },
    )


def test_r3_summary_full(tmp_path: Path) -> None:
    art = tmp_path / "artifacts" / "r3"
    art.mkdir(parents=True)
    _evidence(art)
    s = build_r3_summary(art, tmp_path)
    assert s["val_tune"]["selection"]["selected"] == "bf16_compile"
    assert s["val_tune"]["variants"]["int8_ptq"]["passes_limits"] is False
    assert s["test_eval"]["h4"]["verdict"] == "met"
    assert s["test_eval"]["h4"]["latency_met_by"] == "budget"
    assert [r["platform"] for r in s["roofline"]] == ["colab_a100_sm80", "colab_l4_sm89"]
    assert len(s["sources"]) == 6 and all(len(x["sha256"]) == 64 for x in s["sources"])
    md = render_r3_markdown(s)
    assert "### H4: **met**" in md
    assert "**Selection (pre-set rule): `bf16_compile`**" in md
    assert "`fp8_l4`: AssertionError" in md
    assert "| `int8_ptq` | `fp32_vendor` | 0.5000 |" in md
    assert "pending" not in md


def test_r3_summary_pending(tmp_path: Path) -> None:
    art = tmp_path / "artifacts" / "r3"
    art.mkdir(parents=True)
    s = build_r3_summary(art, tmp_path)
    md = render_r3_markdown(s)
    assert s["sources"] == [] and "## `test_eval`: pending" in md


def test_r3_summary_test_record_history(tmp_path: Path) -> None:
    art = tmp_path / "artifacts" / "r3"
    (art / "history").mkdir(parents=True)
    _evidence(art)
    first = json.loads((art / "variants_test.json").read_text())
    (art / "history" / "test_record1_variants_test.json").write_text(json.dumps(first))
    second = first | {
        "record": 2,
        "record_reason": "the first record's reference was damaged",
        "isolation": "one CUDA process per variant",
        "fingerprints": {"bf16_compile": {"top_scores": [0.9], "max_abs_change_after_sweep": 0.0}},
    }
    _write(art, "variants_test.json", second)
    s = build_r3_summary(art, tmp_path)
    rows = s["test_history"]
    assert [r["record"] for r in rows] == ["record1", "record2"]
    assert [r["isolated"] for r in rows] == [False, True]
    assert rows[1]["static_f1"]["bf16_compile"] is not None
    assert s["test_eval"]["record"] == 2
    assert s["test_eval"]["fingerprint_drift"] == {"bf16_compile": 0.0}
    md = render_r3_markdown(s)
    assert "## `test_eval` record 2 on `colab_l4_sm89`" in md
    assert "Why a further record: the first record's reference was damaged." in md
    assert "### All `test_eval` records" in md
    assert "| record2 | `bbbbbbb` | yes | `bf16_compile` |" in md
