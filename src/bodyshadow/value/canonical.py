"""The canonical body (phase 5a): an upright, arms-down, feet-apart defender.

The counterfactual of design decision 5 is "same position, canonical body" — the body every
point-player model implicitly assumes. It stands at the defender's tracked ground position and, by
default, faces the ball horizontally (`anthropometry.canonical_stance.facing`, a 5b axis).

It emits the **provider's joint names**, so it goes through the one `capsules_from_keypoints`
builder (3a) like any measured body — the canonical body is not special. Vertical positions are
fractions of the height; widths are metres at the canonical height and scale with it, so a
size-matched canonical body (`height=` the Phase 2 estimate) is the whole body scaled.
"""

from collections.abc import Mapping

import numpy as np

from bodyshadow.geometry.frames import GoalFrame

FACINGS = ("ball", "goal_line_normal")


def canonical_facing(
    position_xy: np.ndarray, ball: np.ndarray, goal: GoalFrame, mode: str
) -> np.ndarray:
    """`(D, 2)` unit facing: toward the ball, or straight out of the goal along its normal.

    A defender standing on the ball's ground point faces out of the goal (the ball direction is
    undefined there).
    """
    if mode not in FACINGS:
        raise ValueError(f"canonical facing must be one of {FACINGS}, got {mode!r}")
    position_xy = np.atleast_2d(np.asarray(position_xy, dtype=np.float32))
    out_of_goal = np.broadcast_to(np.asarray(goal.normal[:2], dtype=np.float32), position_xy.shape)
    if mode == "goal_line_normal":
        return np.array(out_of_goal, dtype=np.float32)
    v = np.asarray(ball, dtype=np.float32)[:2] - position_xy
    n = np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = v / n
    return np.where(n > 0, f, out_of_goal).astype(np.float32)


def canonical_keypoints(
    position_xy: np.ndarray,
    facing: np.ndarray,
    names: tuple[str, ...],
    stance: Mapping,
    height: np.ndarray | float | None = None,
) -> np.ndarray:
    """`(D, K, 3)` float32 keypoints in `names` order for `D` canonical bodies.

    `stance` is `anthropometry.canonical_stance`. `height=None` is the fixed canonical height (the
    default counterfactual); an array gives size-matched bodies. A name the stance does not define
    raises, so a new joint in the layout cannot silently become NaN.
    """
    xy = np.atleast_2d(np.asarray(position_xy, dtype=np.float64))
    f = np.atleast_2d(np.asarray(facing, dtype=np.float64))
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    left = np.stack([-f[:, 1], f[:, 0]], axis=1)  # facing rotated +90 deg about z (z up)
    h0 = float(stance["height_m"])
    h = np.full(xy.shape[0], h0) if height is None else np.broadcast_to(height, xy.shape[0])
    h = np.asarray(h, dtype=np.float64)
    k = h / h0  # widths scale with the body
    fr = stance["fractions"]

    def at(along: float | np.ndarray, side: float | np.ndarray, z: np.ndarray) -> np.ndarray:
        """A point `along` the facing and `side` to the left (metres at the canonical height)."""
        ground = xy + (k * along)[:, None] * f + (k * side)[:, None] * left
        return np.concatenate([ground, z[:, None]], axis=1)

    ones = np.ones_like(h)
    half_stance = 0.5 * float(stance["stance_width_m"]) * ones
    half_hip = 0.5 * float(stance["hip_width_m"]) * ones
    half_sh = 0.5 * float(stance["shoulder_width_m"]) * ones
    half_ear = float(stance["ear_half_width_m"]) * ones
    arm = half_sh + float(stance["arm_outboard_m"])
    heel_back = -float(stance["heel_behind_ankle_m"]) * ones
    toe = heel_back + float(stance["foot_length_m"])
    knee_side = 0.5 * (half_hip + half_stance)
    shoulder_z = fr["shoulder"] * h
    zero = np.zeros_like(h)

    points: dict[str, np.ndarray] = {
        "nose": at(float(stance["nose_forward_m"]) * ones, zero, fr["nose"] * h),
        "neck": at(zero, zero, fr["neck"] * h),
        "midHip": at(zero, zero, fr["hip"] * h),
    }
    for sign, s in ((1.0, "l"), (-1.0, "r")):
        points |= {
            f"{s}Ear": at(zero, sign * half_ear, fr["ear"] * h),
            f"{s}Shoulder": at(zero, sign * half_sh, shoulder_z),
            f"{s}Elbow": at(zero, sign * arm, shoulder_z - k * float(stance["elbow_drop_m"])),
            f"{s}Wrist": at(zero, sign * arm, shoulder_z - k * float(stance["wrist_drop_m"])),
            f"{s}Hip": at(zero, sign * half_hip, fr["hip"] * h),
            f"{s}Knee": at(zero, sign * knee_side, fr["knee"] * h),
            f"{s}Ankle": at(zero, sign * half_stance, fr["ankle"] * h),
            f"{s}Heel": at(heel_back, sign * half_stance, fr["heel"] * h),
            f"{s}BigToe": at(toe, sign * half_stance, fr["heel"] * h),
            f"{s}SmallToe": at(toe, sign * half_stance, fr["heel"] * h),  # unused by any capsule
        }
    unknown = [n for n in names if n not in points]
    if unknown:
        raise KeyError(f"canonical stance does not define {unknown}")
    return np.stack([points[n] for n in names], axis=1).astype(np.float32)
