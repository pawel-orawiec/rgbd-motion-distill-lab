"""Widen a pretrained 3-channel RF-DETR stem to RGB + extra channels with zero filters.

RF-DETR's own ``adapt_input_channels`` tiles the RGB filters and rescales them by ``3 / C``,
which changes the pretrained RGB response. Here the RGB filters are kept bit-exact and every
extra input channel starts at zero, so at step 0 the widened model computes exactly what the
pretrained RGB model computes (spec R2 §2). RF-DETR loads a checkpoint whose stem already has
``num_channels`` inputs as is.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

STEM_KEY_SUFFIX = "patch_embeddings.projection.weight"


def _state(ckpt: Mapping[str, Any]) -> Mapping[str, Any]:
    inner = ckpt.get("model")
    return inner if isinstance(inner, Mapping) else ckpt


def stem_key(ckpt: Mapping[str, Any]) -> str:
    keys = [k for k in _state(ckpt) if k.endswith(STEM_KEY_SUFFIX)]
    if len(keys) != 1:
        raise KeyError(f"expected exactly one stem weight '*{STEM_KEY_SUFFIX}', found {keys}")
    return keys[0]


def widen_stem_zero(ckpt: Mapping[str, Any], num_channels: int = 4) -> dict[str, Any]:
    """Copy of ``ckpt`` (flat state dict or ``{"model": state, ...}``) with a widened stem."""
    state = dict(_state(ckpt))
    key = stem_key(ckpt)
    w = state[key]
    if not isinstance(w, torch.Tensor) or w.ndim != 4 or w.shape[1] != 3:
        raise ValueError(
            f"stem {key} must be a (out, 3, kh, kw) tensor, got {getattr(w, 'shape', w)}"
        )
    if num_channels <= 3:
        raise ValueError("num_channels must exceed 3")
    extra = torch.zeros((w.shape[0], num_channels - 3, *w.shape[2:]), dtype=w.dtype)
    state[key] = torch.cat([w, extra], dim=1)
    if "model" in ckpt and isinstance(ckpt["model"], Mapping):
        out = dict(ckpt)
        out["model"] = state
        return out
    return state
