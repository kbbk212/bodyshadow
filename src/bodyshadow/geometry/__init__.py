"""Capsules, ray-capsule, solid angle, occlusion.

The names re-exported here are the only ones other packages may import (phase 3 overview).
"""

from bodyshadow.geometry.capsules import (
    CapsuleSet,
    capsules_from_keypoints,
    derive_keypoints,
    player_heights,
    radius_scale,
    segment_table,
    usable_mask,
)
from bodyshadow.geometry.frames import GoalFrame, random_rigid
from bodyshadow.geometry.goal import GoalGrid, goal_grid, rectangle_solid_angle, solid_angle_weights
from bodyshadow.geometry.occlusion import OcclusionResult, occlusion, occlusion_frame
from bodyshadow.geometry.raycast import ray_hits_capsules
from bodyshadow.geometry.width import WidthResult, projected_width

__all__ = [
    "CapsuleSet",
    "GoalFrame",
    "GoalGrid",
    "OcclusionResult",
    "WidthResult",
    "capsules_from_keypoints",
    "derive_keypoints",
    "goal_grid",
    "occlusion",
    "occlusion_frame",
    "player_heights",
    "projected_width",
    "radius_scale",
    "random_rigid",
    "ray_hits_capsules",
    "rectangle_solid_angle",
    "segment_table",
    "solid_angle_weights",
    "usable_mask",
]
