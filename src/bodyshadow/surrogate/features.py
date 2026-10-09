"""2D-only features per defender-frame for the surrogate (phase 6a).

Inputs are the 10 fps **tracking file** (players and ball), `frame_meta` (camera footprint),
`phases` and our own `sequences` — for every match, pose matches included, so the model is trained
and applied on the same code path. Nothing here reads `pose`, `pose_tracking`, `pose_clean`,
`occlusion`, `delta_v` or the hit store (`tests/surrogate/test_leakage.py` checks the source).

Rows: one per 5 Hz frame (`stream.subsample_hz`) owned by a sequence, per **outfield** player of
the defending team within `stream.defender_radius_m` of the tracked ball — Phase 1's defender
filter, on tracking positions. Keepers are left out: Phase 5 treats the keeper as a point, never a
body, so there is no body quantity to predict for them.

Frame: normalised like everything else (the attacking team attacks toward +x, the defended goal is
at `x = +L/2` with `L` from `match_meta`). Kinematics are computed in the raw frame over whole runs
(`kinematics.py`) and rotated with the positions.

`FEATURES` is the single registry: it names every model input, its family, units and definition.
`docs/phase6_features.md` is rendered from it, 6b iterates it for SHAP grouping, and the leakage
tests check it. Columns not in `FEATURES` (`KEY_COLS`, `AUX_COLS`) are row identity and plotting
aids — group keys for cross-validation, never inputs.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.geometry import (
    GoalFrame,
    GoalGrid,
    capsules_from_keypoints,
    goal_grid,
    occlusion_frame,
    projected_width,
)
from bodyshadow.io import coords
from bodyshadow.io.convert import scan
from bodyshadow.io.joints import JOINTS
from bodyshadow.io.phases import owned_frame_rows
from bodyshadow.io.schemas import BALL_ID
from bodyshadow.io.stream import kept_kp_ids
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.surrogate.kinematics import kinematics
from bodyshadow.value.canonical import canonical_facing, canonical_keypoints
from bodyshadow.value.shot_value import location_base

CM_PER_M = 100.0
DENSITY_CHUNK = 50_000  # defender rows per dense distance block: (rows, players) float32
FALLBACK = "fallback"  # phase labels of tracking-fallback sequences (no SkillCorner phase)
BALL_ZONES = ("box", "final_third", "middle_third", "first_third")
PHASES_OF_PLAY = ("open_play", "set_piece", "transition")


@dataclass(frozen=True)
class FeatureSpec:
    family: str  # motion | geometry | density | context | quality
    kind: str  # num | bool | cat
    units: str
    description: str
    source: str  # the input columns it is computed from


FAMILIES = ("motion", "geometry", "density", "context", "quality")

# name, family, kind, units, source, description
_REGISTRY = [
    (
        "speed",
        "motion",
        "num",
        "m/s",
        "tracking x, y",
        "Defender speed; Savitzky-Golay first derivative over `deriv_window_s`, centred.",
    ),
    (
        "accel_long",
        "motion",
        "num",
        "m/s^2",
        "tracking x, y",
        "Acceleration along the heading (positive = speeding up).",
    ),
    (
        "accel_lat",
        "motion",
        "num",
        "m/s^2",
        "tracking x, y",
        "Acceleration across the heading (positive = to the left).",
    ),
    (
        "closing_speed_ball",
        "motion",
        "num",
        "m/s",
        "tracking; ball",
        "Rate at which the defender-ball distance shrinks, `-d/dt |p - ball|`.",
    ),
    (
        "approach_cos",
        "motion",
        "num",
        "-",
        "tracking; ball",
        "cos of the angle from the velocity to the defender->ball direction (null when still).",
    ),
    (
        "approach_sin",
        "motion",
        "num",
        "-",
        "tracking; ball",
        "sin of the same angle (positive = ball to the left of the run).",
    ),
    (
        "heading_ball_cos",
        "motion",
        "num",
        "-",
        "tracking; ball",
        "cos of the gated heading relative to the defender->ball direction.",
    ),
    ("heading_ball_sin", "motion", "num", "-", "tracking; ball", "sin of the same angle."),
    (
        "heading_goal_cos",
        "motion",
        "num",
        "-",
        "tracking; match_meta",
        "cos of the gated heading relative to the defender->own-goal-centre direction.",
    ),
    ("heading_goal_sin", "motion", "num", "-", "tracking; match_meta", "sin of the same angle."),
    (
        "heading_valid",
        "motion",
        "bool",
        "-",
        "tracking",
        "Speed >= `heading_min_speed_mps` on this frame (else the heading is held for "
        "`heading_hold_s`, then null).",
    ),
    ("dist_ball", "geometry", "num", "m", "tracking; ball", "Horizontal defender-ball distance."),
    (
        "dist_goal",
        "geometry",
        "num",
        "m",
        "tracking; match_meta",
        "Distance to the centre of the defended goal line.",
    ),
    (
        "perp_ball_goal_line",
        "geometry",
        "num",
        "m",
        "tracking; ball",
        "Unsigned distance from the line through the ball and the goal centre.",
    ),
    (
        "along_ball_goal_line",
        "geometry",
        "num",
        "-",
        "tracking; ball",
        "Projection on the ball->goal-centre segment as a fraction (0 = ball, 1 = goal; "
        "unclipped).",
    ),
    (
        "in_goal_cone",
        "geometry",
        "bool",
        "-",
        "tracking; ball",
        "Tracked position inside the 2D triangle ball - left post - right post.",
    ),
    (
        "dist_nearest_attacker",
        "geometry",
        "num",
        "m",
        "tracking",
        "Distance to the nearest player of the attacking team.",
    ),
    (
        "dist_nearest_teammate",
        "geometry",
        "num",
        "m",
        "tracking",
        "Distance to the nearest other defending player (keeper included).",
    ),
    (
        "canonical_omega",
        "geometry",
        "num",
        "-",
        "tracking; ball; config",
        "Omega of the canonical body (5a) at the tracked position facing the ball: the "
        "point-player answer, and baseline B2 for Omega.",
    ),
    (
        "canonical_width_m",
        "geometry",
        "num",
        "m",
        "tracking; ball; config",
        "Projected width of that canonical body across the ball->goal direction: baseline B2 for "
        "width.",
    ),
    (
        "n_att_within_r",
        "density",
        "num",
        "count",
        "tracking",
        "Attackers within `density_radius_m`.",
    ),
    (
        "n_def_within_r",
        "density",
        "num",
        "count",
        "tracking",
        "Other defenders within `density_radius_m`.",
    ),
    (
        "n_def_between_ball_goal",
        "density",
        "num",
        "count",
        "tracking; ball",
        "Other outfield defenders inside the ball-goal-mouth triangle.",
    ),
    (
        "ball_speed",
        "context",
        "num",
        "m/s",
        "ball x, y",
        "Horizontal ball speed (same derivative filter).",
    ),
    (
        "ball_z",
        "context",
        "num",
        "m",
        "ball z",
        "Tracked ball height (null when the provider gives none).",
    ),
    (
        "ball_detected",
        "context",
        "bool",
        "-",
        "ball is_detected",
        "The ball is detected, not extrapolated.",
    ),
    (
        "ball_zone",
        "context",
        "cat",
        "-",
        "ball; match_meta",
        "box (defended penalty area) / final_third / middle_third / first_third, thirds named from "
        "the attacking team's direction.",
    ),
    (
        "ball_base_value",
        "context",
        "num",
        "-",
        "ball; config",
        "The 5a location term `base(ball)` of the shot-value function (0 outside shooting range).",
    ),
    (
        "phase_type",
        "context",
        "cat",
        "-",
        "phases",
        "SkillCorner phase type of the attacking team (`fallback` for tracking-fallback "
        "sequences). The defending team's `oop_phase_type` is left out: in all 20 matches it is a "
        "one-to-one relabel of this (build_up = high_block, create = medium_block, ...).",
    ),
    (
        "phase_of_play",
        "context",
        "cat",
        "-",
        "phases; sequences",
        "open_play / set_piece / transition (rule in `context_features`).",
    ),
    (
        "seq_elapsed_s",
        "context",
        "num",
        "s",
        "sequences",
        "Seconds since the sequence (phase) started.",
    ),
    (
        "is_detected",
        "quality",
        "bool",
        "-",
        "tracking is_detected",
        "The defender is detected, not extrapolated.",
    ),
    (
        "in_camera_view",
        "quality",
        "bool",
        "-",
        "frame_meta",
        "Tracked position inside the camera footprint quadrilateral (`image_corners_projection`).",
    ),
]
FEATURES: dict[str, FeatureSpec] = {
    name: FeatureSpec(family, kind, units, desc, source)
    for name, family, kind, units, source, desc in _REGISTRY
}

KEY_COLS = ("match_id", "frame", "player_id")
AUX_COLS = (
    "period",
    "sequence_id",
    "possession_id",
    "team_id",
    "t_s",
    "x_m",
    "y_m",
    "ball_x_m",
    "ball_y_m",
)


def feature_names(kind: str | None = None) -> list[str]:
    return [n for n, s in FEATURES.items() if kind is None or s.kind == kind]


# --- small vector helpers (numpy, float64 inside, float32 out) ---


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def _unit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.hypot(x, y)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, x / n, np.nan), np.where(n > 0, y / n, np.nan)


def in_triangle(px, py, ax, ay, bx, by, cx, cy) -> np.ndarray:
    """Point(s) inside or on the triangle `abc` (either orientation), broadcasting."""
    d1 = _cross(bx - ax, by - ay, px - ax, py - ay)
    d2 = _cross(cx - bx, cy - by, px - bx, py - by)
    d3 = _cross(ax - cx, ay - cy, px - cx, py - cy)
    neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(neg & pos)


def in_polygon(px: np.ndarray, py: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Crossing-number test of points `(N,)` against per-point polygons `(N, V)`."""
    inside = np.zeros(px.shape, dtype=bool)
    nv = vx.shape[1]
    for i in range(nv):
        x1, y1, x2, y2 = vx[:, i], vy[:, i], vx[:, (i + 1) % nv], vy[:, (i + 1) % nv]
        straddles = (y1 > py) != (y2 > py)
        with np.errstate(invalid="ignore", divide="ignore"):
            x_at = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
        inside ^= straddles & (px < x_at)
    return inside


# --- families ---


def motion_features(d: pl.DataFrame, goal: GoalFrame) -> pl.DataFrame:
    """Motion family on normalised defender rows (needs `x, y, vx, vy, heading_*, ball_*`)."""
    g = d.select("x", "y", "vx", "vy", "speed", "heading_cos", "heading_sin", "bx", "by", "bvx",
                 "bvy").to_numpy().astype(np.float64).T  # fmt: skip
    x, y, vx, vy, speed, hc, hs, bx, by, bvx, bvy = g
    ux, uy = _unit(bx - x, by - y)
    gx, gy = _unit(float(goal.centre[0]) - x, float(goal.centre[1]) - y)
    with np.errstate(invalid="ignore", divide="ignore"):
        vhx, vhy = np.where(speed > 0, vx / speed, np.nan), np.where(speed > 0, vy / speed, np.nan)
    cols = {
        "closing_speed_ball": ux * (vx - bvx) + uy * (vy - bvy),
        "approach_cos": vhx * ux + vhy * uy,
        "approach_sin": _cross(vhx, vhy, ux, uy),
        "heading_ball_cos": hc * ux + hs * uy,
        "heading_ball_sin": _cross(hc, hs, ux, uy),
        "heading_goal_cos": hc * gx + hs * gy,
        "heading_goal_sin": _cross(hc, hs, gx, gy),
    }
    return d.select(*KEY_COLS, "speed", "accel_long", "accel_lat", "heading_valid").with_columns(
        pl.Series(k, v.astype(np.float32)).fill_nan(None) for k, v in cols.items()
    )


def geometry_features(d: pl.DataFrame, goal: GoalFrame) -> pl.DataFrame:
    """Distances, the ball-goal line and the goal cone, from tracked positions only."""
    x, y, bx, by = d.select("x", "y", "bx", "by").to_numpy().astype(np.float64).T
    cx, cy = float(goal.centre[0]), float(goal.centre[1])
    half = 0.5 * goal.width
    sx, sy = cx - bx, cy - by
    s2 = sx * sx + sy * sy
    with np.errstate(invalid="ignore", divide="ignore"):
        along = np.where(s2 > 0, ((x - bx) * sx + (y - by) * sy) / s2, np.nan)
        perp = np.where(s2 > 0, np.abs(_cross(sx, sy, x - bx, y - by)) / np.sqrt(s2), np.nan)
    cone = in_triangle(x, y, bx, by, cx, cy - half, cx, cy + half)
    f32 = np.float32
    return d.select(*KEY_COLS).with_columns(
        pl.Series("dist_ball", np.hypot(bx - x, by - y).astype(f32)),
        pl.Series("dist_goal", np.hypot(cx - x, cy - y).astype(f32)),
        pl.Series("perp_ball_goal_line", perp.astype(f32)).fill_nan(None),
        pl.Series("along_ball_goal_line", along.astype(f32)).fill_nan(None),
        pl.Series("in_goal_cone", cone),
    )


def density_features(d: pl.DataFrame, everyone: pl.DataFrame, goal: GoalFrame,
                     radius_m: float) -> pl.DataFrame:  # fmt: skip
    """Nearest attacker/teammate, counts within `radius_m`, outfield teammates in the goal cone.

    `everyone`: every player on the pitch at the same frames (`frame, player_id, team_id, is_gk, x,
    y`, normalised). Dense `(frames, players)` arrays, processed in blocks of defender rows.
    """
    frames = np.unique(everyone["frame"].to_numpy())
    pids = np.unique(everyone["player_id"].to_numpy())
    F, P = frames.size, pids.size
    X = np.full((F, P), np.nan, np.float32)
    Y = np.full((F, P), np.nan, np.float32)
    fi = np.searchsorted(frames, everyone["frame"].to_numpy())
    pi = np.searchsorted(pids, everyone["player_id"].to_numpy())
    X[fi, pi] = everyone["x"].to_numpy()
    Y[fi, pi] = everyone["y"].to_numpy()
    team_of = dict(zip(everyone["player_id"].to_list(), everyone["team_id"].to_list(), strict=True))
    gk_of = dict(zip(everyone["player_id"].to_list(), everyone["is_gk"].to_list(), strict=True))
    team = np.array([team_of[p] for p in pids.tolist()], np.int64)
    gk = np.array([bool(gk_of[p]) for p in pids.tolist()])

    r_fi = np.searchsorted(frames, d["frame"].to_numpy())
    r_pi = np.searchsorted(pids, d["player_id"].to_numpy())
    att = d["attacking_team_id"].to_numpy().astype(np.int64)
    dfn = d["team_id"].to_numpy().astype(np.int64)
    x, y = d["x"].to_numpy(), d["y"].to_numpy()
    bx, by = d["bx"].to_numpy(), d["by"].to_numpy()
    cx, cy, half = float(goal.centre[0]), float(goal.centre[1]), 0.5 * goal.width

    R = d.height
    near_att = np.full(R, np.nan, np.float32)
    near_mate = np.full(R, np.nan, np.float32)
    n_att = np.zeros(R, np.int8)
    n_def = np.zeros(R, np.int8)
    n_cone = np.zeros(R, np.int8)
    for s in range(0, R, DENSITY_CHUNK):
        sl = slice(s, min(s + DENSITY_CHUNK, R))
        px, py = X[r_fi[sl]], Y[r_fi[sl]]
        present = np.isfinite(px)
        dist = np.hypot(px - x[sl, None], py - y[sl, None])
        is_att = present & (team[None, :] == att[sl, None])
        not_self = np.arange(P)[None, :] != r_pi[sl, None]
        is_mate = present & (team[None, :] == dfn[sl, None]) & not_self
        with np.errstate(invalid="ignore"):
            near_att[sl] = np.min(np.where(is_att, dist, np.inf), axis=1)
            near_mate[sl] = np.min(np.where(is_mate, dist, np.inf), axis=1)
            n_att[sl] = (is_att & (dist <= radius_m)).sum(axis=1)
            n_def[sl] = (is_mate & (dist <= radius_m)).sum(axis=1)
            cone = in_triangle(px, py, bx[sl, None], by[sl, None], cx, cy - half, cx, cy + half)
        n_cone[sl] = (is_mate & ~gk[None, :] & cone).sum(axis=1)
    near_att[~np.isfinite(near_att)] = np.nan
    near_mate[~np.isfinite(near_mate)] = np.nan
    return d.select(*KEY_COLS).with_columns(
        pl.Series("dist_nearest_attacker", near_att).fill_nan(None),
        pl.Series("dist_nearest_teammate", near_mate).fill_nan(None),
        pl.Series("n_att_within_r", n_att),
        pl.Series("n_def_within_r", n_def),
        pl.Series("n_def_between_ball_goal", n_cone),
    )


def kp_names(cfg: Config) -> tuple[str, ...]:
    """The keypoint layout the canonical body is built in: the streamed (kept) joints."""
    return tuple(JOINTS[i] for i in kept_kp_ids(cfg))


def canonical_features(
    d: pl.DataFrame, goal: GoalFrame, grid: GoalGrid, cfg: Config
) -> pl.DataFrame:
    """`canonical_omega` and `canonical_width_m`: the 5a canonical body at the tracked position.

    One geometry call per frame for all its defenders, like `compute_occlusion`. Each defender's
    Omega is its own (teammates do not occlude each other in it). Null when the ball sits inside
    the canonical body (as for the measured target).
    """
    names = kp_names(cfg)
    stance = cfg.anthropometry.canonical_stance
    mode = str(stance.facing)
    fallback_z = np.float32(cfg.geometry.ball_height_fallback_m)
    d = d.sort("frame", "player_id")
    frame = d["frame"].to_numpy()
    xy = d.select("x", "y").to_numpy().astype(np.float32)
    ball = d.select("bx", "by", "bz").to_numpy().astype(np.float32)
    ball[~np.isfinite(ball[:, 2]), 2] = fallback_z
    omega = np.full(d.height, np.nan, np.float32)
    width = np.full(d.height, np.nan, np.float32)
    starts = np.flatnonzero(np.r_[True, frame[1:] != frame[:-1]])
    ends = np.r_[starts[1:], frame.size]
    for s, e in zip(starts, ends, strict=True):
        b = ball[s]
        face = canonical_facing(xy[s:e], b, goal, mode)
        kp = canonical_keypoints(xy[s:e], face, names, stance)
        caps, _ = capsules_from_keypoints(kp, names, cfg, scale=np.ones(e - s, np.float32))
        omega[s:e] = occlusion_frame(b, caps, grid, cfg).omega
        width[s:e] = projected_width(caps, grid.centres.mean(axis=0) - b).union_m
    return d.select(*KEY_COLS).with_columns(
        pl.Series("canonical_omega", omega).fill_nan(None),
        pl.Series("canonical_width_m", width).fill_nan(None),
    )


def sequence_context(seqs: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Per sequence: start frame, phase labels, and how its possession began.

    A possession starts with a **restart** when it is the first sequence of the period or follows
    the previous sequence by more than `stream.possession_gap_frames` (dead ball), and with a
    **turnover** when it follows the other team's sequence directly.
    """
    gap = int(cfg.stream.possession_gap_frames)
    s = seqs.sort("period", "frame_start").with_columns(
        pl.col("frame_end").shift(1).over("period").alias("prev_end"),
        pl.col("attacking_team_id").shift(1).over("period").alias("prev_att"),
    )
    kind = (
        pl.when(pl.col("prev_end").is_null() | (pl.col("frame_start") - pl.col("prev_end") > gap))
        .then(pl.lit("restart"))
        .when(pl.col("prev_att") != pl.col("attacking_team_id"))
        .then(pl.lit("turnover"))
        .otherwise(pl.lit("continuation"))
    )
    poss = (
        s.with_columns(kind.alias("poss_kind"))
        .group_by("possession_id")
        .agg(pl.all().sort_by("frame_start").first())
        .select("possession_id", pl.col("frame_start").alias("poss_start"), "poss_kind")
    )
    return s.join(poss, on="possession_id", how="left").select(
        "sequence_id",
        pl.col("frame_start").alias("seq_start"),
        pl.col("phase_type").cast(pl.String).fill_null(FALLBACK),
        "poss_start",
        "poss_kind",
    )


def context_features(d: pl.DataFrame, seq_ctx: pl.DataFrame, goal: GoalFrame, cfg: Config,
                     fps: int) -> pl.DataFrame:  # fmt: skip
    """Ball context and phase labels.

    `phase_of_play` (first that applies): **set_piece** — SkillCorner `set_play`, or within
    `surrogate.set_piece_window_s` of a possession that began with a restart; **transition** —
    `transition` / `quick_break`, or within `surrogate.transition_window_s` of a possession that
    began with a turnover; else **open_play**.
    """
    sc = cfg.surrogate
    L = 2.0 * float(goal.centre[0])
    t = d.join(seq_ctx, on="sequence_id", how="left")
    since_poss = (pl.col("frame") - pl.col("poss_start")) / fps
    after_restart = (pl.col("poss_kind") == "restart") & (since_poss <= sc.set_piece_window_s)
    after_turnover = (pl.col("poss_kind") == "turnover") & (since_poss <= sc.transition_window_s)
    phase_of_play = (
        pl.when((pl.col("phase_type") == "set_play") | after_restart)
        .then(pl.lit("set_piece"))
        .when(pl.col("phase_type").is_in(["transition", "quick_break"]) | after_turnover)
        .then(pl.lit("transition"))
        .otherwise(pl.lit("open_play"))
    )
    box_x = 0.5 * L - float(sc.penalty_area_depth_m)
    box_half_y = 0.5 * float(sc.penalty_area_width_m)
    zone = (
        pl.when((pl.col("bx") >= box_x) & (pl.col("by").abs() <= box_half_y))
        .then(pl.lit("box"))
        .when(pl.col("bx") > L / 6.0)
        .then(pl.lit("final_third"))
        .when(pl.col("bx") >= -L / 6.0)
        .then(pl.lit("middle_third"))
        .otherwise(pl.lit("first_third"))
    )  # fmt: skip
    frames = d.select("frame", "bx", "by", "bz").unique("frame").sort("frame")
    fallback_z = float(cfg.geometry.ball_height_fallback_m)
    base = [
        location_base(np.array([bx, by, fallback_z if bz is None else bz]), goal, cfg.value)
        for bx, by, bz in frames.select("bx", "by", "bz").iter_rows()
    ]
    base_df = frames.select("frame", pl.Series("ball_base_value", base, dtype=pl.Float32))
    return t.join(base_df, on="frame", how="left").select(
        *KEY_COLS,
        pl.col("ball_speed"),
        pl.col("bz").alias("ball_z"),
        "ball_detected",
        zone.alias("ball_zone"),
        "ball_base_value",
        "phase_type",
        phase_of_play.alias("phase_of_play"),
        ((pl.col("frame") - pl.col("seq_start")) / fps).cast(pl.Float32).alias("seq_elapsed_s"),
    )


def camera_view(d: pl.DataFrame, cam: pl.DataFrame) -> pl.DataFrame:
    """`in_camera_view` in the raw pitch frame; null when the frame has no camera footprint."""
    corners = ("tl", "tr", "br", "bl")  # polygon order around the footprint
    t = d.select(*KEY_COLS, "raw_x", "raw_y").join(cam, on="frame", how="left")
    vx = t.select([pl.col(f"cam_x_{c}").cast(pl.Float64) / CM_PER_M for c in corners]).to_numpy()
    vy = t.select([pl.col(f"cam_y_{c}").cast(pl.Float64) / CM_PER_M for c in corners]).to_numpy()
    px, py = t["raw_x"].to_numpy().astype(np.float64), t["raw_y"].to_numpy().astype(np.float64)
    known = np.isfinite(vx).all(axis=1) & np.isfinite(vy).all(axis=1)
    inside = in_polygon(px, py, np.nan_to_num(vx), np.nan_to_num(vy))
    flag = pl.DataFrame({"inside": inside, "known": known}).select(
        pl.when(pl.col("known")).then(pl.col("inside")).alias("in_camera_view")
    )
    return t.select(*KEY_COLS).hstack(flag)


# --- assembly ---


@dataclass(frozen=True)
class MatchInputs:
    match_id: int
    fps: int
    step: int  # tracking frames between feature instants
    goal: GoalFrame
    players: pl.DataFrame  # player_id, team_id, is_gk
    dirs: pl.DataFrame  # period, team_id, raw_dir
    seqs: pl.DataFrame
    seq_ctx: pl.DataFrame


def load_match(cfg: Config, match_id: int) -> MatchInputs:
    pq = cfg.paths.parquet_root
    meta = scan(pq, "match_meta", [match_id]).collect()
    seqs = scan(cfg.paths.derived_root, "sequences", [match_id]).collect()
    if seqs.height == 0:
        raise FileNotFoundError(f"no sequences for match {match_id}: run scripts.build_sequences")
    fps = int(cfg.data.tracking_fps)
    hz = int(cfg.stream.subsample_hz)
    if fps % hz:
        raise ValueError(f"subsample_hz={hz} does not divide tracking_fps={fps}")
    return MatchInputs(
        match_id=match_id,
        fps=fps,
        step=fps // hz,
        goal=GoalFrame.canonical(cfg, float(meta["pitch_length_m"][0])),
        players=scan(pq, "players", [match_id])
        .select("player_id", "team_id", pl.col("is_gk").fill_null(False))
        .collect(),
        dirs=coords.raw_directions_from_table(meta),
        seqs=seqs,
        seq_ctx=sequence_context(seqs, cfg),
    )


def _positions(lf: pl.LazyFrame, period: int) -> pl.DataFrame:
    return (
        lf.filter(pl.col("period") == period)
        .select(
            "period",
            "frame",
            "player_id",
            (pl.col("x_cm").cast(pl.Float32) / CM_PER_M).alias("x"),
            (pl.col("y_cm").cast(pl.Float32) / CM_PER_M).alias("y"),
            "is_detected",
        )  # fmt: skip
        .collect()
    )


def period_rows(cfg: Config, mi: MatchInputs, period: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """`(defender rows, everyone)` for one period: normalised positions, kinematics, ball."""
    pq, mid = cfg.paths.parquet_root, mi.match_id
    sc = cfg.surrogate
    labels = owned_frame_rows(mi.seqs.filter(pl.col("period") == period), mi.step).join(
        mi.dirs.rename({"team_id": "attacking_team_id"}).filter(pl.col("period") == period),
        on="attacking_team_id",
    )
    if labels.height == 0:
        return pl.DataFrame(), pl.DataFrame()
    keep = labels["frame"].implode()

    trk = kinematics(_positions(scan(pq, "tracking", [mid]), period), mi.fps, sc)
    ball_lf = scan(pq, "ball", [mid]).with_columns(pl.lit(BALL_ID, pl.Int32).alias("player_id"))
    bkin = kinematics(_positions(ball_lf, period), mi.fps, sc)
    bz = (
        scan(pq, "ball", [mid])
        .filter(pl.col("period") == period)
        .select("frame", (pl.col("z_cm").cast(pl.Float32) / CM_PER_M).alias("bz"))
        .collect()
    )
    s = pl.col("raw_dir").cast(pl.Float32)
    ball = (
        bkin.filter(pl.col("frame").is_in(keep) & pl.col("x").is_not_null())
        .join(labels.select("frame", "raw_dir"), on="frame")
        .join(bz, on="frame", how="left")
        .select(
            "frame",
            (pl.col("x") * s).alias("bx"),
            (pl.col("y") * s).alias("by"),
            "bz",
            (pl.col("vx") * s).alias("bvx"),
            (pl.col("vy") * s).alias("bvy"),
            pl.col("speed").alias("ball_speed"),
            pl.col("is_detected").alias("ball_detected"),
        )  # fmt: skip
    )
    everyone = (
        trk.filter(pl.col("frame").is_in(keep) & pl.col("x").is_not_null())
        .join(mi.players, on="player_id", how="inner")
        .join(labels, on="frame")
        .with_columns(
            pl.col("x").alias("raw_x"),
            pl.col("y").alias("raw_y"),
            *[
                (pl.col(c) * s).alias(c)
                for c in ("x", "y", "vx", "vy", "heading_cos", "heading_sin")
            ],
        )
    )
    r2 = float(cfg.stream.defender_radius_m) ** 2
    d = (
        everyone.filter((pl.col("team_id") == pl.col("defending_team_id")) & ~pl.col("is_gk"))
        .join(ball, on="frame", how="inner")
        .filter((pl.col("x") - pl.col("bx")) ** 2 + (pl.col("y") - pl.col("by")) ** 2 <= r2)
        .with_columns(
            pl.lit(mid, pl.Int32).alias("match_id"),
            pl.col("period").cast(pl.Int8),
            (pl.col("frame") / mi.fps).cast(pl.Float32).alias("t_s"),
        )
        .sort("frame", "player_id")
    )
    return d, everyone.select("frame", "player_id", "team_id", "is_gk", "x", "y")


def build_features(d: pl.DataFrame, everyone: pl.DataFrame, cam: pl.DataFrame, mi: MatchInputs,
                   grid: GoalGrid, cfg: Config) -> pl.DataFrame:  # fmt: skip
    """Join the families onto the defender rows; every float column float32."""
    parts = [
        motion_features(d, mi.goal),
        geometry_features(d, mi.goal),
        density_features(d, everyone, mi.goal, float(cfg.surrogate.density_radius_m)),
        canonical_features(d, mi.goal, grid, cfg),
        context_features(d, mi.seq_ctx, mi.goal, cfg, mi.fps),
        camera_view(d, cam),
    ]
    out = d.select(
        *KEY_COLS, "period", "sequence_id", "possession_id", "team_id", "t_s",
        pl.col("x").alias("x_m"), pl.col("y").alias("y_m"),
        pl.col("bx").alias("ball_x_m"), pl.col("by").alias("ball_y_m"), "is_detected",
    )  # fmt: skip
    for p in parts:
        out = out.join(p, on=list(KEY_COLS), how="left")
    floats = [c for c, dt in out.schema.items() if dt in (pl.Float32, pl.Float64)]
    out = out.with_columns(
        pl.col(floats).cast(pl.Float32).fill_nan(None)
    )  # missing = null, not NaN
    return out.select(*KEY_COLS, *AUX_COLS, *FEATURES)


def match_features(cfg: Config, match_id: int, grid: GoalGrid | None = None) -> pl.DataFrame:
    """Every defender-frame of one match (both periods), from tracking, events and phases only."""
    mi = load_match(cfg, match_id)
    if grid is None:
        grid = goal_grid(mi.goal, int(cfg.geometry.goal_grid.nx), int(cfg.geometry.goal_grid.nz))
    cam_cols = [f"cam_{a}_{c}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
    out = []
    for period in (1, 2):
        assert_available_ram(
            cfg.runtime.min_free_ram_gb, f"surrogate features {match_id} p{period}"
        )
        d, everyone = period_rows(cfg, mi, period)
        if d.height == 0:
            continue
        cam = (
            scan(cfg.paths.parquet_root, "frame_meta", [match_id])
            .filter((pl.col("period") == period) & (pl.col("frame") % mi.step == 0))
            .select("frame", *cam_cols)
            .collect()
        )
        out.append(build_features(d, everyone, cam, mi, grid, cfg))
    if not out:
        return pl.DataFrame()
    return pl.concat(out)


def as_matrix(
    df: pl.DataFrame,
    names: list[str] | None = None,
    categories: Mapping[str, list[str]] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Feature table -> float32 matrix for XGBoost: bools 0/1, categoricals one-hot, nulls NaN.

    `categories` fixes the one-hot levels (pass the training levels when predicting, so train and
    apply columns line up); by default every observed level is used.
    """
    names = list(FEATURES) if names is None else names
    cols, out_names = [], []
    for n in names:
        kind = FEATURES[n].kind
        if kind == "cat":
            levels = (categories or {}).get(n) or sorted(df[n].drop_nulls().unique().to_list())
            for lv in levels:
                cols.append((df[n] == lv).fill_null(False).cast(pl.Float32).to_numpy())
                out_names.append(f"{n}={lv}")
        else:
            cols.append(df[n].cast(pl.Float32).fill_nan(None).to_numpy().astype(np.float32))
            out_names.append(n)
    X = np.column_stack(cols).astype(np.float32) if cols else np.empty((df.height, 0), np.float32)
    return X, out_names
