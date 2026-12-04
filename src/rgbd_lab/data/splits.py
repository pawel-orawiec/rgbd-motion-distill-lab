"""Pre-registered, deterministic scene-disjoint split rule.

1. **Families**: scenes with an identical multiset of object ids are re-arrangements of the
   same objects and are always kept in the same split (stricter than scene-disjoint).
2. **Strata** by object count per scene: ``low`` (<= 5), ``mid`` (6-7), ``high`` (>= 8).
3. Inside each stratum, families are shuffled with ``numpy.random.default_rng(seed)`` and
   dealt: the first ``test_per_stratum`` families to ``test_eval``, the next
   ``val_per_stratum`` to ``val_tune``, the rest to ``train_distill``.

Frame selection: ``val_tune`` / ``test_eval`` keep the near-top-down views (camera elevation in
``eval_elevations``, i.e. <= 35 deg from vertical, closest to a conveyor camera) and every
``azimuth_stride``-th view per elevation; ``train_distill`` keeps every view.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

SPLITS = ("train_distill", "val_tune", "test_eval")


@dataclass(frozen=True)
class SplitRule:
    seed: int = 20261204
    low_max_objects: int = 5
    mid_max_objects: int = 7
    test_per_stratum: int = 2
    val_per_stratum: int = 1
    eval_elevations: tuple[int, ...] = (55, 65, 75)
    azimuth_stride: int = 2

    def as_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["eval_elevations"] = list(self.eval_elevations)
        return d


def scene_families(scene_objects: Mapping[int, Sequence[int]]) -> list[list[int]]:
    """Group scenes whose sorted object-id multisets are identical."""
    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for sid in sorted(scene_objects):
        groups[tuple(sorted(scene_objects[sid]))].append(sid)
    return sorted(groups.values(), key=lambda g: g[0])


def stratum(n_objects: int, rule: SplitRule) -> str:
    if n_objects <= rule.low_max_objects:
        return "low"
    if n_objects <= rule.mid_max_objects:
        return "mid"
    return "high"


def assign_splits(
    scene_objects: Mapping[int, Sequence[int]], rule: SplitRule = SplitRule()
) -> dict[str, list[int]]:
    """Deterministic family-aware, clutter-stratified scene split."""
    rng = np.random.default_rng(rule.seed)
    out: dict[str, list[int]] = {s: [] for s in SPLITS}
    by_stratum: dict[str, list[list[int]]] = defaultdict(list)
    for fam in scene_families(scene_objects):
        by_stratum[stratum(len(scene_objects[fam[0]]), rule)].append(fam)
    for name in ("low", "mid", "high"):
        fams = by_stratum.get(name, [])
        order = rng.permutation(len(fams)).tolist()
        for rank, idx in enumerate(order):
            if rank < rule.test_per_stratum:
                dest = "test_eval"
            elif rank < rule.test_per_stratum + rule.val_per_stratum:
                dest = "val_tune"
            else:
                dest = "train_distill"
            out[dest].extend(fams[idx])
    return {k: sorted(v) for k, v in out.items()}


def select_frames(
    elevations_by_image: Mapping[int, int], split: str, rule: SplitRule = SplitRule()
) -> list[int]:
    """Image ids kept for ``split`` given each image's camera elevation (degrees)."""
    if split == "train_distill":
        return sorted(elevations_by_image)
    keep: list[int] = []
    for elev in rule.eval_elevations:
        ids = sorted(i for i, e in elevations_by_image.items() if e == elev)
        keep.extend(ids[:: rule.azimuth_stride])
    return sorted(keep)
