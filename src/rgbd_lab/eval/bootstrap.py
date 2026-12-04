"""Cluster bootstrap confidence intervals (clusters = scenes; frames within a scene correlate)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

Stat = Callable[[NDArray[np.float64]], float]


def percentile_stat(q: float) -> Stat:
    def f(x: NDArray[np.float64]) -> float:
        return float(np.percentile(x, q)) if x.size else float("nan")

    return f


def cluster_bootstrap(
    values: Sequence[float] | NDArray[np.float64],
    clusters: Sequence[object],
    stat: Stat,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float | int]:
    """Percentile cluster bootstrap of ``stat`` over ``values`` grouped by ``clusters``.

    Each replicate resamples whole clusters with replacement and pools their values. Returns
    the point estimate, the two-sided 95% interval (``ci95_low``/``ci95_high``) and the
    one-sided 95% upper confidence bound (``ucb95``, 95th percentile of the replicates).
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size != len(clusters):
        raise ValueError("values and clusters must have the same length")
    if v.size == 0:
        nan = float("nan")
        return {"point": nan, "ci95_low": nan, "ci95_high": nan, "ucb95": nan, "n_clusters": 0}
    labels = np.asarray([str(c) for c in clusters])
    uniq = np.unique(labels)
    groups = [v[labels == c] for c in uniq]
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(groups), size=len(groups))
        reps[b] = stat(np.concatenate([groups[i] for i in idx]))
    return {
        "point": stat(v),
        "ci95_low": float(np.percentile(reps, 2.5)),
        "ci95_high": float(np.percentile(reps, 97.5)),
        "ucb95": float(np.percentile(reps, 95.0)),
        "n_clusters": int(len(groups)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def paired_cluster_bootstrap(
    a: Sequence[float] | NDArray[np.float64],
    b: Sequence[float] | NDArray[np.float64],
    clusters: Sequence[object],
    stat: Stat,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float | int]:
    """Bootstrap of ``stat(a) - stat(b)`` on paired values resampled by whole clusters.

    ``a[i]`` and ``b[i]`` are the same unit (for example one GT instance) under two conditions;
    each replicate draws the same clusters for both, so the interval reflects the pairing.
    """
    va, vb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if not va.size == vb.size == len(clusters):
        raise ValueError("a, b and clusters must have the same length")
    if va.size == 0:
        nan = float("nan")
        return {"point": nan, "ci95_low": nan, "ci95_high": nan, "n": 0, "n_clusters": 0}
    labels = np.asarray([str(c) for c in clusters])
    uniq = np.unique(labels)
    idx_by = [np.flatnonzero(labels == c) for c in uniq]
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for r in range(n_boot):
        pick = np.concatenate([idx_by[i] for i in rng.integers(0, len(idx_by), size=len(idx_by))])
        reps[r] = stat(va[pick]) - stat(vb[pick])
    return {
        "point": stat(va) - stat(vb),
        "ci95_low": float(np.percentile(reps, 2.5)),
        "ci95_high": float(np.percentile(reps, 97.5)),
        "n": int(va.size),
        "n_clusters": int(len(idx_by)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }
