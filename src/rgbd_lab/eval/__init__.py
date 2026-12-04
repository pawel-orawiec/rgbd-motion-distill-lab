"""3D centroid (mm) and class-agnostic instance-mask evaluation."""

from rgbd_lab.eval.bootstrap import cluster_bootstrap, percentile_stat
from rgbd_lab.eval.centroid import DEFAULT_CENTROID, CentroidConfig, robust_centroid_mm
from rgbd_lab.eval.metrics import (
    REGIMES,
    FrameEval,
    aggregate,
    coco_ap,
    evaluate_frame,
    frame_counts,
    hungarian_match,
    iou_matrix,
)
from rgbd_lab.eval.timing import latency_summary

__all__ = [
    "DEFAULT_CENTROID",
    "REGIMES",
    "CentroidConfig",
    "FrameEval",
    "aggregate",
    "cluster_bootstrap",
    "coco_ap",
    "evaluate_frame",
    "frame_counts",
    "hungarian_match",
    "iou_matrix",
    "latency_summary",
    "percentile_stat",
    "robust_centroid_mm",
]
