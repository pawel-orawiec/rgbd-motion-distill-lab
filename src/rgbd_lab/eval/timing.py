"""Rule-1 latency statistics (inputs are synchronized per-frame GPU timings in ms)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

FRAME_PERIOD_MS = 1000.0 / 30.0  # 33.3 ms at 30 Hz
SYSTEM1_BUDGET_MS = 10.0
MIN_WARMUP = 20
MIN_TIMED = 200


def latency_summary(
    times_ms: Sequence[float], *, warmup: int, peak_vram_gib: float | None = None
) -> dict[str, float | int | bool | None]:
    """p50/p95/p99/max, deadline miss rates vs 33.3 ms and 10 ms, and Rule-1 compliance."""
    t = np.asarray(times_ms, dtype=np.float64)
    if t.size == 0:
        raise ValueError("no timed frames")
    return {
        "n_timed": int(t.size),
        "n_warmup": int(warmup),
        "rule1_compliant": bool(t.size >= MIN_TIMED and warmup >= MIN_WARMUP),
        "mean_ms": float(t.mean()),
        "p50_ms": float(np.percentile(t, 50)),
        "p95_ms": float(np.percentile(t, 95)),
        "p99_ms": float(np.percentile(t, 99)),
        "max_ms": float(t.max()),
        "miss_rate_33ms": float((t > FRAME_PERIOD_MS).mean()),
        "miss_rate_10ms": float((t > SYSTEM1_BUDGET_MS).mean()),
        "peak_vram_gib": peak_vram_gib,
    }
