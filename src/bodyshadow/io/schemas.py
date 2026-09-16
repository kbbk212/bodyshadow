"""pandera-polars schemas for every table (02 §6.4). Nothing downstream defines its own schema.

Positions are int16 centimetres in the provider's raw orientation, except `events`, which
SkillCorner already normalised to the attacking direction. `frame` is always the 10 fps tracking
clock; `pose_frame` is the 25 fps pose clock. Writers validate every batch before writing.
"""

import pandera.polars as pa
import polars as pl
from pandera.api.polars.types import PolarsData

from bodyshadow.io.joints import JOINTS

INT16_MAX_CM = 32767


class _Strict(pa.DataFrameModel):
    class Config:
        strict = True  # no undeclared columns
        coerce = False  # writers must produce the right dtypes; validation does not paper over it


class Players(_Strict):
    match_id: pl.Int32
    player_id: pl.Int32
    trackable_object: pl.Int32
    team_id: pl.Int32
    number: pl.Int16 = pa.Field(nullable=True)
    role_name: pl.Categorical = pa.Field(nullable=True)
    role_acronym: pl.Categorical = pa.Field(nullable=True)
    position_group: pl.Categorical = pa.Field(nullable=True)
    is_gk: pl.Boolean
    start_s: pl.Float32 = pa.Field(nullable=True)
    end_s: pl.Float32 = pa.Field(nullable=True)

    class Config(_Strict.Config):
        unique = ["match_id", "player_id"]


class MatchMeta(_Strict):
    match_id: pl.Int32
    home_team_id: pl.Int32
    away_team_id: pl.Int32
    pitch_length_m: pl.Float32
    pitch_width_m: pl.Float32
    home_side_p1: pl.Categorical
    home_side_p2: pl.Categorical
    p1_start_frame: pl.Int32
    p1_end_frame: pl.Int32
    p2_start_frame: pl.Int32
    p2_end_frame: pl.Int32


class Tracking(_Strict):
    match_id: pl.Int32
    period: pl.Int8 = pa.Field(isin=[1, 2])
    frame: pl.Int32 = pa.Field(ge=0)
    t_s: pl.Float32
    player_id: pl.Int32
    x_cm: pl.Int16 = pa.Field(nullable=True)
    y_cm: pl.Int16 = pa.Field(nullable=True)
    is_detected: pl.Boolean = pa.Field(nullable=True)


class Ball(_Strict):
    match_id: pl.Int32
    period: pl.Int8 = pa.Field(isin=[1, 2])
    frame: pl.Int32 = pa.Field(ge=0)
    t_s: pl.Float32
    x_cm: pl.Int16 = pa.Field(nullable=True)
    y_cm: pl.Int16 = pa.Field(nullable=True)
    z_cm: pl.Int16 = pa.Field(nullable=True)
    is_detected: pl.Boolean = pa.Field(nullable=True)


class FrameMeta(_Strict):
    match_id: pl.Int32
    period: pl.Int8 = pa.Field(isin=[1, 2])
    frame: pl.Int32 = pa.Field(ge=0)
    possession_player_id: pl.Int32 = pa.Field(nullable=True)
    possession_group: pl.Categorical = pa.Field(nullable=True)
    # camera footprint corners, cm; int32 because corners can project far off the pitch
    cam_x_tl: pl.Int32 = pa.Field(nullable=True)
    cam_y_tl: pl.Int32 = pa.Field(nullable=True)
    cam_x_tr: pl.Int32 = pa.Field(nullable=True)
    cam_y_tr: pl.Int32 = pa.Field(nullable=True)
    cam_x_bl: pl.Int32 = pa.Field(nullable=True)
    cam_y_bl: pl.Int32 = pa.Field(nullable=True)
    cam_x_br: pl.Int32 = pa.Field(nullable=True)
    cam_y_br: pl.Int32 = pa.Field(nullable=True)


class Events(_Strict):
    match_id: pl.Int32
    event_id: pl.String
    event_index: pl.Int32
    event_type: pl.Categorical
    event_subtype: pl.Categorical = pa.Field(nullable=True)
    period: pl.Int8 = pa.Field(isin=[1, 2])
    frame_start: pl.Int32
    frame_end: pl.Int32
    player_id: pl.Int32 = pa.Field(nullable=True)
    team_id: pl.Int32 = pa.Field(nullable=True)
    phase_index: pl.Int32 = pa.Field(nullable=True)
    x_start_cm: pl.Int16 = pa.Field(nullable=True)
    y_start_cm: pl.Int16 = pa.Field(nullable=True)
    x_end_cm: pl.Int16 = pa.Field(nullable=True)
    y_end_cm: pl.Int16 = pa.Field(nullable=True)
    end_type: pl.Categorical = pa.Field(nullable=True)
    start_type: pl.Categorical = pa.Field(nullable=True)
    game_interruption_before: pl.Categorical = pa.Field(nullable=True)
    game_interruption_after: pl.Categorical = pa.Field(nullable=True)
    pass_outcome: pl.Categorical = pa.Field(nullable=True)
    player_targeted_id: pl.Int32 = pa.Field(nullable=True)
    targeted_x_reception_cm: pl.Int16 = pa.Field(nullable=True)
    targeted_y_reception_cm: pl.Int16 = pa.Field(nullable=True)
    high_pass: pl.Boolean = pa.Field(nullable=True)
    pass_distance_m: pl.Float32 = pa.Field(nullable=True)
    pass_angle: pl.Float32 = pa.Field(nullable=True)
    xpass_completion: pl.Float32 = pa.Field(nullable=True)
    is_header: pl.Boolean = pa.Field(nullable=True)
    one_touch: pl.Boolean = pa.Field(nullable=True)
    lead_to_shot: pl.Boolean = pa.Field(nullable=True)
    lead_to_goal: pl.Boolean = pa.Field(nullable=True)
    fully_extrapolated: pl.Boolean = pa.Field(nullable=True)
    is_pass_reception_matched: pl.Boolean = pa.Field(nullable=True)

    class Config(_Strict.Config):
        unique = ["match_id", "event_id"]


class Phases(_Strict):
    match_id: pl.Int32
    phase_index: pl.Int32
    period: pl.Int8 = pa.Field(isin=[1, 2])
    frame_start: pl.Int32
    frame_end: pl.Int32
    team_in_possession_id: pl.Int32
    phase_type: pl.Categorical
    oop_phase_type: pl.Categorical = pa.Field(nullable=True)
    lead_to_shot: pl.Boolean = pa.Field(nullable=True)
    lead_to_goal: pl.Boolean = pa.Field(nullable=True)
    team_possession_loss: pl.Boolean = pa.Field(nullable=True)

    class Config(_Strict.Config):
        unique = ["match_id", "phase_index"]


class Pose(_Strict):
    match_id: pl.Int32
    period: pl.Int8 = pa.Field(isin=[1, 2])
    pose_frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    kp: pl.Int8 = pa.Field(ge=0, lt=len(JOINTS))
    x_cm: pl.Int16
    y_cm: pl.Int16
    z_cm: pl.Int16
    p90_err_mm: pl.UInt16 = pa.Field(nullable=True)


class PoseTracking(_Strict):
    match_id: pl.Int32
    period: pl.Int8 = pa.Field(isin=[1, 2])
    pose_frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32  # ball = -1
    x_cm: pl.Int16 = pa.Field(nullable=True)
    y_cm: pl.Int16 = pa.Field(nullable=True)
    z_cm: pl.Int16 = pa.Field(nullable=True)  # ball only
    is_detected: pl.Boolean = pa.Field(nullable=True)
    has_joints: pl.Boolean


BALL_ID = -1


# --- Derived tables (written by pipeline stages via runtime.checkpoint.write_chunk) ---


class _FiveHz(_Strict):
    """Tables keyed by the 10 fps `frame` at 5 Hz: even frames only (pose_frame = 2.5 x frame)."""

    @pa.check("frame")
    def frame_is_even(cls, data: PolarsData) -> pl.LazyFrame:
        return data.lazyframe.select(pl.col(data.key) % 2 == 0)


class Sequences(_Strict):
    """One row per SkillCorner phase of play (phase 1). Frames on the 10 fps clock."""

    match_id: pl.Int32
    sequence_id: pl.Int32  # = phases.phase_index
    possession_id: pl.Int32 = pa.Field(ge=0)
    period: pl.Int8 = pa.Field(isin=[1, 2])
    frame_start: pl.Int32 = pa.Field(ge=0)
    frame_end: pl.Int32 = pa.Field(ge=0)
    attacking_team_id: pl.Int32
    defending_team_id: pl.Int32
    phase_type: pl.Categorical = pa.Field(nullable=True)  # null for fallback sequences
    end_reason: pl.Categorical
    source: pl.Categorical

    class Config(_Strict.Config):
        unique = ["match_id", "sequence_id"]

    @pa.check("source")
    def source_known(cls, data: PolarsData) -> pl.LazyFrame:
        return data.lazyframe.select(pl.col(data.key).cast(pl.String).is_in(SEQUENCE_SOURCES))

    @pa.dataframe_check
    def frames_ordered(cls, data: PolarsData) -> pl.LazyFrame:
        return data.lazyframe.select(pl.col("frame_end") >= pl.col("frame_start"))

    @pa.dataframe_check
    def teams_differ(cls, data: PolarsData) -> pl.LazyFrame:
        return data.lazyframe.select(pl.col("attacking_team_id") != pl.col("defending_team_id"))


SEQUENCE_SOURCES = ["phase", "fallback"]


class FrameLabels(_FiveHz):
    """Per 5 Hz frame: owning sequence and the ball, **normalised** to the attacking team (phase 1).

    Frames outside every sequence keep a row with null labels: they belong to neither team's
    defensive phase.
    """

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    sequence_id: pl.Int32 = pa.Field(nullable=True)
    possession_id: pl.Int32 = pa.Field(nullable=True)
    attacking_team_id: pl.Int32 = pa.Field(nullable=True)
    defending_team_id: pl.Int32 = pa.Field(nullable=True)
    ball_x_cm: pl.Int16 = pa.Field(nullable=True)
    ball_y_cm: pl.Int16 = pa.Field(nullable=True)
    ball_z_cm: pl.Int16 = pa.Field(nullable=True)
    ball_detected: pl.Boolean = pa.Field(nullable=True)

    class Config(_FiveHz.Config):
        unique = ["match_id", "frame"]


class PoseClean(_FiveHz):
    """Cleaned pose at 5 Hz, **normalised** and **ground-anchored** (phase 2).

    Long format like `pose`: a joint masked by cleaning and not interpolated produces no row.
    """

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    kp: pl.Int8 = pa.Field(ge=0, lt=len(JOINTS))
    x_cm: pl.Int16
    y_cm: pl.Int16
    z_cm: pl.Int16
    p90_err_mm: pl.UInt16 = pa.Field(nullable=True)
    flag_bone: pl.UInt8  # bitmask, one bit per bone group
    flag_swap: pl.Boolean
    interpolated: pl.Boolean
    ground_offset_cm: pl.Int16 = pa.Field(nullable=True)  # null when no foot joint in the window

    class Config(_FiveHz.Config):
        unique = ["match_id", "frame", "player_id", "kp"]


class PlayerBoneMedians(_Strict):
    """Per player and bone: match-wide median length (phase 2 pass 1). `height_est_m` repeats per
    player; null when outside the sanity range (the reference height is used instead)."""

    match_id: pl.Int32
    player_id: pl.Int32
    bone: pl.Categorical
    median_m: pl.Float32 = pa.Field(ge=0)
    mad_m: pl.Float32 = pa.Field(ge=0)
    n: pl.Int32 = pa.Field(ge=0)
    height_est_m: pl.Float32 = pa.Field(nullable=True)

    class Config(_Strict.Config):
        unique = ["match_id", "player_id", "bone"]


class Occlusion(_FiveHz):
    """Per defender at 5 Hz: goal-grid occlusion from the ball's viewpoint (phase 3c).

    The four geometry columns are **null when the body was not usable** (phase 2 rule) or when the
    ball was inside it — a body we could not see is not a body that blocks nothing. A defender the
    cull proved to block nothing has `omega = 0` and `culled = true`.
    """

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    omega: pl.Float32 = pa.Field(nullable=True, ge=0, le=1)
    omega_uniform: pl.Float32 = pa.Field(nullable=True, ge=0, le=1)
    blocked_sr: pl.Float32 = pa.Field(nullable=True, ge=0)
    projected_width_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    facing_cos: pl.Float32 = pa.Field(nullable=True)
    facing_sin: pl.Float32 = pa.Field(nullable=True)
    ball_inside: pl.Boolean
    culled: pl.Boolean

    class Config(_FiveHz.Config):
        unique = ["match_id", "frame", "player_id"]


class BoneSamples(_FiveHz):
    """Phase 2 pass 1: bone lengths after error mask, ground anchoring and swap repair (5 Hz,
    in-radius defenders). `bone` indexes `anthropometry.segments` in file order."""

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    bone: pl.Int8 = pa.Field(ge=0)
    length_m: pl.Float32 = pa.Field(ge=0)

    class Config(_FiveHz.Config):
        unique = ["match_id", "frame", "player_id", "bone"]


class HeightSamples(_FiveHz):
    """Phase 2 pass 1: top-of-head height per defender-frame, anchored and raw (5 Hz)."""

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    upright: pl.Boolean
    head_top_m: pl.Float32 = pa.Field(nullable=True)  # ground-anchored
    head_top_raw_m: pl.Float32 = pa.Field(nullable=True)  # provider z datum

    class Config(_FiveHz.Config):
        unique = ["match_id", "frame", "player_id"]


class PoseCoverage(_FiveHz):
    """Phase 2: one row per in-radius defender-frame (5 Hz) with the cleaning outcome, in the
    order the loss causes are attributed. `x_cm, y_cm` are normalised; raw = value x attack_sign."""

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    x_cm: pl.Int16 = pa.Field(nullable=True)
    y_cm: pl.Int16 = pa.Field(nullable=True)
    attack_sign: pl.Int8 = pa.Field(isin=[-1, 1])
    dist_ball_m: pl.Float32 = pa.Field(nullable=True)
    has_joints: pl.Boolean  # provider delivered any joint
    core_raw_ok: pl.Boolean  # all core joints delivered
    error_ok: pl.Boolean  # ... and within max_joint_err_cm
    ground_ok: pl.Boolean  # valid ground offset
    bone_ok: pl.Boolean  # no bone flag on pose.usable_segments
    usable: pl.Boolean  # final rule (clean.py docstring)

    class Config(_FiveHz.Config):
        unique = ["match_id", "frame", "player_id"]


class BoneCV(_Strict):
    """Phase 2: per sequence, player and bone — sums for the coefficient of variation of bone
    length at 5 Hz. `*_raw` / `*_clean` use every sample of that stage (the effect of cleaning,
    including removed outliers); `*_both` use only frames where both exist (does cleaning distort?).
    """

    match_id: pl.Int32
    sequence_id: pl.Int32
    player_id: pl.Int32
    bone: pl.Int8 = pa.Field(ge=0)
    n_raw: pl.Int32 = pa.Field(ge=0)
    sum_raw: pl.Float32
    sumsq_raw: pl.Float32
    n_clean: pl.Int32 = pa.Field(ge=0)
    sum_clean: pl.Float32
    sumsq_clean: pl.Float32
    n_both: pl.Int32 = pa.Field(ge=0)
    sum_raw_both: pl.Float32
    sumsq_raw_both: pl.Float32
    sum_clean_both: pl.Float32
    sumsq_clean_both: pl.Float32

    class Config(_Strict.Config):
        unique = ["match_id", "sequence_id", "player_id", "bone"]


DERIVED_TABLES: dict[str, type[pa.DataFrameModel]] = {
    "sequences": Sequences,
    "frame_labels": FrameLabels,
    "pose_clean": PoseClean,
    "player_bone_medians": PlayerBoneMedians,
    "occlusion": Occlusion,
    "bone_samples": BoneSamples,
    "height_samples": HeightSamples,
    "pose_coverage": PoseCoverage,
    "bone_cv": BoneCV,
}

RAW_TABLES: dict[str, type[pa.DataFrameModel]] = {
    "players": Players,
    "match_meta": MatchMeta,
    "tracking": Tracking,
    "ball": Ball,
    "frame_meta": FrameMeta,
    "events": Events,
    "phases": Phases,
    "pose": Pose,
    "pose_tracking": PoseTracking,
}
