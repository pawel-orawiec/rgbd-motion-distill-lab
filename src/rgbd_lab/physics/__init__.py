"""Conveyor motion and sensor timing physics (global-shutter depth, rolling-shutter RGB)."""

from rgbd_lab.physics.camera import Camera
from rgbd_lab.physics.motion import (
    CompensationMode,
    MotionParams,
    add_stereo_depth_noise,
    belt_dir_from_yaw,
    belt_dir_on_plane,
    compensate_rgb_points,
    depth_jump_map,
    forward_rs_project,
    perturb_params,
    rgb_row_time,
    stereo_depth_sigma_mm,
    synthesize_rolling_shutter,
    unwarp_to_depth_time,
)

__all__ = [
    "Camera",
    "CompensationMode",
    "MotionParams",
    "add_stereo_depth_noise",
    "belt_dir_from_yaw",
    "belt_dir_on_plane",
    "compensate_rgb_points",
    "depth_jump_map",
    "forward_rs_project",
    "perturb_params",
    "rgb_row_time",
    "stereo_depth_sigma_mm",
    "synthesize_rolling_shutter",
    "unwarp_to_depth_time",
]
