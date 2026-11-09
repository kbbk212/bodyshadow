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
    # on_ball_engagement fields (phase 7c): outcomes and descriptors only, never model covariates
    player_in_possession_id: pl.Int32 = pa.Field(nullable=True)
    associated_player_possession_event_id: pl.String = pa.Field(nullable=True)
    force_backward: pl.Boolean = pa.Field(nullable=True)
    beaten_by_possession: pl.Boolean = pa.Field(nullable=True)
    beaten_by_movement: pl.Boolean = pa.Field(nullable=True)
    stop_possession_danger: pl.Boolean = pa.Field(nullable=True)
    reduce_possession_danger: pl.Boolean = pa.Field(nullable=True)
    pressing_chain_end_type: pl.Categorical = pa.Field(nullable=True)
    goal_side_start: pl.Boolean = pa.Field(nullable=True)
    angle_of_engagement: pl.Float32 = pa.Field(nullable=True)  # degrees, provider frame
    interplayer_distance_start_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    # off_ball_run fields (phase 7j): outcomes and descriptors only, never model covariates
    duration_s: pl.Float32 = pa.Field(nullable=True, ge=0)
    targeted: pl.Boolean = pa.Field(nullable=True)
    received: pl.Boolean = pa.Field(nullable=True)
    dangerous: pl.Boolean = pa.Field(nullable=True)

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


class Passes(_Strict):
    """One row per pass that survived the phase 4a filters (phase 4a).

    `frame_event` is the provider's release frame on the 10 fps clock; `pose_frame_release` is the
    refined release on the 25 fps pose clock and `frame_release` the nearest even tracking frame
    (the 5 Hz grid the pose tables live on). Geometry columns are in the **normalised** frame: the
    passing team attacks toward +x.
    """

    match_id: pl.Int32
    pass_id: pl.String
    possession_id: pl.Int32
    period: pl.Int8 = pa.Field(isin=[1, 2])
    frame_event: pl.Int32 = pa.Field(ge=0)
    frame_release: pl.Int32 = pa.Field(ge=0)
    pose_frame_release: pl.Int32 = pa.Field(ge=0)
    release_refined: pl.Boolean
    passer_id: pl.Int32
    team_id: pl.Int32
    receiver_id: pl.Int32
    completed: pl.Int8 = pa.Field(isin=[0, 1])
    outcome_raw: pl.Categorical
    high_pass: pl.Boolean = pa.Field(nullable=True)
    height_class: pl.Categorical
    height_source: pl.Categorical
    phase_type: pl.Categorical
    length_m: pl.Float32 = pa.Field(ge=0)
    v_pass_mps: pl.Float32 = pa.Field(nullable=True)
    angle_to_goal: pl.Float32
    origin_x_m: pl.Float32
    origin_y_m: pl.Float32
    n_def_in_lane: pl.Int8 = pa.Field(ge=0)
    pressure_passer_m: pl.Float32 = pa.Field(nullable=True)
    pressure_receiver_m: pl.Float32 = pa.Field(nullable=True)
    xpass_sc: pl.Float32 = pa.Field(nullable=True)
    is_pass_reception_matched: pl.Boolean = pa.Field(nullable=True)

    class Config(_Strict.Config):
        unique = ["match_id", "pass_id"]


class PassDefenderFeatures(_Strict):
    """Every defending outfield player near a pass lane, with lane and body features (phase 4a).

    Lane columns come from tracking only; body columns are null when the pose was unusable at the
    release. `slot` is the model slot (0-based, nearest the lane first) or null for defenders that
    were not selected.
    """

    match_id: pl.Int32
    pass_id: pl.String
    player_id: pl.Int32
    slot: pl.Int8 = pa.Field(nullable=True)
    along: pl.Float32 = pa.Field(nullable=True)
    perp_dist_m: pl.Float32 = pa.Field(ge=0)
    side: pl.Int8
    t_ball_s: pl.Float32 = pa.Field(nullable=True)
    t_def_s: pl.Float32 = pa.Field(nullable=True)
    margin_s: pl.Float32 = pa.Field(nullable=True)
    closing_mps: pl.Float32 = pa.Field(nullable=True)
    in_lane: pl.Boolean
    width_union_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    width_extent_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    width_full_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    cos_phi: pl.Float32 = pa.Field(nullable=True)
    sin_phi: pl.Float32 = pa.Field(nullable=True)
    body_usable: pl.Boolean
    padded: pl.Boolean

    class Config(_Strict.Config):
        unique = ["match_id", "pass_id", "player_id"]


class PassModelTable(_Strict):
    """The wide modelling table: one row per pass (phase 4a).

    `strict = False`, uniquely among our schemas: the per-slot columns are named from
    `passblock.defenders_per_pass`, so their number is a config choice, not a schema constant. The
    pass-level columns below are fixed and checked; `scripts/build_pass_features.py` additionally
    asserts that every expected slot column is present.
    """

    match_id: pl.Int32
    pass_id: pl.String
    possession_id: pl.Int32
    completed: pl.Int8 = pa.Field(isin=[0, 1])
    body_ok: pl.Boolean  # every real slot usable (a padded slot is nothing to measure)
    body_ok_strict: pl.Boolean  # k real slots, all usable
    n_padded: pl.Int8 = pa.Field(ge=0)

    class Config(_Strict.Config):
        strict = False
        unique = ["match_id", "pass_id"]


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


class DeltaV(_FiveHz):
    """Per usable defender in a shooting-zone frame: measured vs canonical body (phase 5b).

    `dV = V_cf - V_meas` is positive when the measured body lowers the modelled threat more than a
    canonical body at the same position would; `dV = dV_size + dV_posture`. A defender the cull
    proved to block nothing in either body has every delta 0 and `culled = true`. The deltas are
    null when the ball was inside the measured or the canonical body (a contact frame).
    """

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    base: pl.Float32 = pa.Field(ge=0, le=1)
    V_meas: pl.Float32 = pa.Field(ge=0, le=1)
    V_cf: pl.Float32 = pa.Field(nullable=True, ge=0, le=1)
    dV: pl.Float32 = pa.Field(nullable=True)
    dV_size: pl.Float32 = pa.Field(nullable=True)
    dV_posture: pl.Float32 = pa.Field(nullable=True)
    dOmega_q: pl.Float32 = pa.Field(nullable=True)
    dOmega_sr: pl.Float32 = pa.Field(nullable=True)
    culled: pl.Boolean
    keeper_found: pl.Boolean

    class Config(_FiveHz.Config):
        unique = ["match_id", "frame", "player_id"]


class SurrogateFeatures(_FiveHz):
    """Per outfield defender-frame at 5 Hz: 2D-only features from tracking (phase 6a).

    Every match, pose or not. The registry of what each column means is
    `bodyshadow.surrogate.features.FEATURES`; `period` .. `ball_y_m` are row identity and plotting
    aids, never model inputs. Positions are **normalised** (attacking team toward +x).
    """

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    period: pl.Int8 = pa.Field(isin=[1, 2])
    sequence_id: pl.Int32
    possession_id: pl.Int32
    team_id: pl.Int32
    t_s: pl.Float32 = pa.Field(ge=0)
    x_m: pl.Float32
    y_m: pl.Float32
    ball_x_m: pl.Float32
    ball_y_m: pl.Float32
    # motion
    speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    accel_long: pl.Float32 = pa.Field(nullable=True)
    accel_lat: pl.Float32 = pa.Field(nullable=True)
    closing_speed_ball: pl.Float32 = pa.Field(nullable=True)
    approach_cos: pl.Float32 = pa.Field(nullable=True)
    approach_sin: pl.Float32 = pa.Field(nullable=True)
    heading_ball_cos: pl.Float32 = pa.Field(nullable=True)
    heading_ball_sin: pl.Float32 = pa.Field(nullable=True)
    heading_goal_cos: pl.Float32 = pa.Field(nullable=True)
    heading_goal_sin: pl.Float32 = pa.Field(nullable=True)
    heading_valid: pl.Boolean
    # geometry
    dist_ball: pl.Float32 = pa.Field(ge=0)
    dist_goal: pl.Float32 = pa.Field(ge=0)
    perp_ball_goal_line: pl.Float32 = pa.Field(nullable=True, ge=0)
    along_ball_goal_line: pl.Float32 = pa.Field(nullable=True)
    in_goal_cone: pl.Boolean
    dist_nearest_attacker: pl.Float32 = pa.Field(nullable=True, ge=0)
    dist_nearest_teammate: pl.Float32 = pa.Field(nullable=True, ge=0)
    canonical_omega: pl.Float32 = pa.Field(nullable=True, ge=0, le=1)
    canonical_width_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    # density
    n_att_within_r: pl.Int8 = pa.Field(ge=0)
    n_def_within_r: pl.Int8 = pa.Field(ge=0)
    n_def_between_ball_goal: pl.Int8 = pa.Field(ge=0)
    # context
    ball_speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    ball_z: pl.Float32 = pa.Field(nullable=True)
    ball_detected: pl.Boolean = pa.Field(nullable=True)
    ball_zone: pl.String = pa.Field(isin=["box", "final_third", "middle_third", "first_third"])
    ball_base_value: pl.Float32 = pa.Field(ge=0, le=1)
    phase_type: pl.String
    phase_of_play: pl.String = pa.Field(isin=["open_play", "set_piece", "transition"])
    seq_elapsed_s: pl.Float32 = pa.Field(ge=0)
    # quality
    is_detected: pl.Boolean = pa.Field(nullable=True)
    in_camera_view: pl.Boolean = pa.Field(nullable=True)

    class Config(_FiveHz.Config):
        unique = ["match_id", "frame", "player_id"]


class SurrogateTrain(SurrogateFeatures):
    """The surrogate training table (phase 6a): `SurrogateFeatures` on the pose matches, usable
    bodies only, thinned to `surrogate.train_hz` per player, with the pose-derived targets."""

    omega: pl.Float32 = pa.Field(ge=0, le=1)
    projected_width_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    target_culled: pl.Boolean
    dV: pl.Float32 = pa.Field(nullable=True)  # null outside the shooting zone or on contact
    in_delta_v: pl.Boolean
    facing_rel_cos: pl.Float32 = pa.Field(nullable=True)
    facing_rel_sin: pl.Float32 = pa.Field(nullable=True)


class SurrogatePred(_FiveHz):
    """Surrogate predictions per outfield defender-frame at 5 Hz, every match (phase 6b).

    `usable` is the covered region (detected and in camera view) the surrogate is applied in; it
    plays the role `pose_coverage.usable` plays in Phase 5's exposure. Predictions are null outside
    it; `dV_hat` is 0 outside the shooting zone, as in Phase 5.
    """

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    usable: pl.Boolean
    in_shooting_zone: pl.Boolean
    omega_hat: pl.Float32 = pa.Field(nullable=True, ge=0, le=1)
    width_hat: pl.Float32 = pa.Field(nullable=True, ge=0)
    dV_hat: pl.Float32 = pa.Field(nullable=True)
    facing_cos_hat: pl.Float32 = pa.Field(
        nullable=True, ge=-1, le=1
    )  # body facing vs the ball (6b 3b)

    class Config(_FiveHz.Config):
        unique = ["match_id", "frame", "player_id"]


class CoverLanes(_Strict):
    """One row per lane from the ball carrier to an outfield teammate at a possession instant
    (phase 7b). Geometry is in the **normalised** frame (the carrier's team attacks toward +x).

    `instant_id` numbers the kept instants of a match in frame order; `event_id` is the
    `player_possession` event the instant came from. `chosen` is null unless the possession ends
    in a pass (`ends_in_pass`); then it says whether this receiver was `player_targeted_id`.
    """

    match_id: pl.Int32
    instant_id: pl.Int32 = pa.Field(ge=0)
    receiver_id: pl.Int32
    event_id: pl.String
    frame: pl.Int32 = pa.Field(ge=0)
    period: pl.Int8 = pa.Field(isin=[1, 2])
    possession_id: pl.Int32  # `sequences.possession_id` (per match); -1 when the event has no phase
    carrier_id: pl.Int32
    attacking_team_id: pl.Int32
    origin_is_carrier: pl.Boolean
    lane_m: pl.Float32 = pa.Field(ge=0)
    forward_m: pl.Float32
    receiver_x_m: pl.Float32  # normalised; for the threat-weighted arm's location look-up
    receiver_y_m: pl.Float32
    receiver_pressure_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    receiver_detected: pl.Boolean
    chosen: pl.Boolean = pa.Field(nullable=True)
    ends_in_pass: pl.Boolean

    class Config(_Strict.Config):
        unique = ["match_id", "instant_id", "receiver_id"]


class CoverShadow(_Strict):
    """Every outfield defender on a lane (`0 < along < 1`, `perp_dist_m < shadow.near_lane_m`),
    with the widths of the variants that need a body (phase 7b).

    Shadow flags are derived, not stored (`shadow.cover.closed`). Body widths are across the lane
    direction; they are null outside the pose matches and wherever the body is unusable — never the
    dot. The habit width needs the calibration constant fitted on both pose matches, so it is
    joined at evaluation time (`shadow.cover.habit_widths`), not stored here.
    """

    match_id: pl.Int32
    instant_id: pl.Int32 = pa.Field(ge=0)
    receiver_id: pl.Int32
    player_id: pl.Int32
    along: pl.Float32 = pa.Field(gt=0, lt=1)
    perp_dist_m: pl.Float32 = pa.Field(ge=0)
    defender_detected: pl.Boolean
    width_measured_m: pl.Float32 = pa.Field(nullable=True, ge=0)  # ground band
    width_full_m: pl.Float32 = pa.Field(nullable=True, ge=0)  # full height (arm)
    width_canonical_m: pl.Float32 = pa.Field(nullable=True, ge=0)  # 5a canonical, ground band
    projected_width_m: pl.Float32 = pa.Field(nullable=True, ge=0)  # `occlusion`, for the habit c

    class Config(_Strict.Config):
        unique = ["match_id", "instant_id", "receiver_id", "player_id"]


class CoverExposure(_Strict):
    """The denominator: every outfield defender on the pitch at a kept instant (phase 7b)."""

    match_id: pl.Int32
    instant_id: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    team_id: pl.Int32
    present: pl.Boolean
    detected: pl.Boolean
    dist_ball_m: pl.Float32 = pa.Field(nullable=True, ge=0)

    class Config(_Strict.Config):
        unique = ["match_id", "instant_id", "player_id"]


ENGAGE_DROP_REASONS = [
    "not_outfield_defender", "label_mismatch", "carrier_missing", "no_facing", "ball_missing",
]  # fmt: skip


class Engagements(_FiveHz):
    """Every candidate `on_ball_engagement` at its 5 Hz frame `f0` (phase 7c, `shadow/engage.py`).

    `drop_reason` is null for kept units. Positions are normalised to the carrier's attack.
    `force_backward` is a provider **outcome**, never a covariate (O10).
    """

    match_id: pl.Int32
    event_id: pl.String
    period: pl.Int8 = pa.Field(isin=[1, 2])
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    carrier_id: pl.Int32 = pa.Field(nullable=True)
    team_id: pl.Int32 = pa.Field(nullable=True)
    possession_id: pl.Int32  # `frame_labels.possession_id` at f0 (per match); -1 without a label
    sequence_id: pl.Int32  # -1 without a label
    subtype: pl.Categorical
    drop_reason: pl.Categorical = pa.Field(nullable=True, isin=ENGAGE_DROP_REASONS)
    facing_cos: pl.Float32 = pa.Field(nullable=True, ge=-1, le=1)
    width_hat: pl.Float32 = pa.Field(nullable=True, ge=0)
    facing_measured_cos: pl.Float32 = pa.Field(nullable=True)
    progress_m: pl.Float32 = pa.Field(nullable=True)
    progress_3s_m: pl.Float32 = pa.Field(nullable=True)
    progress_8s_m: pl.Float32 = pa.Field(nullable=True)
    progress_truncated: pl.Boolean
    lost_3s: pl.Boolean
    force_backward: pl.Boolean = pa.Field(nullable=True)
    dist_carrier_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    goal_side: pl.Boolean = pa.Field(nullable=True)
    carrier_x_m: pl.Float32 = pa.Field(nullable=True)
    carrier_y_m: pl.Float32 = pa.Field(nullable=True)
    carrier_speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    carrier_detected: pl.Boolean = pa.Field(nullable=True)
    closing_speed: pl.Float32 = pa.Field(nullable=True)
    n_def_between: pl.Int8 = pa.Field(nullable=True, ge=0)
    phase_type: pl.Categorical = pa.Field(nullable=True)
    position_group: pl.Categorical = pa.Field(nullable=True)
    ball_base_value: pl.Float32 = pa.Field(nullable=True, ge=0, le=1)
    placebo_id: pl.Int32 = pa.Field(nullable=True)
    placebo_facing_cos: pl.Float32 = pa.Field(nullable=True, ge=-1, le=1)
    placebo_dist_m: pl.Float32 = pa.Field(nullable=True, ge=0)

    class Config(_FiveHz.Config):
        unique = ["match_id", "event_id"]


class PressLanes(_Strict):
    """Phase 7d: carrier -> outfield teammate lanes at each press instant (engagement start).

    7b's `carrier` lanes (normalised to the carrier's attack) plus the press columns. `chosen` comes
    from the possession linked by `associated_player_possession_event_id` (null without a pass).
    """

    match_id: pl.Int32
    event_id: pl.String  # the engagement
    receiver_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    period: pl.Int8 = pa.Field(isin=[1, 2])
    possession_id: pl.Int32
    carrier_id: pl.Int32
    presser_id: pl.Int32
    attacking_team_id: pl.Int32
    subtype: pl.Categorical
    presser_dist_m: pl.Float32 = pa.Field(ge=0)
    lane_m: pl.Float32 = pa.Field(ge=0)
    forward_m: pl.Float32
    receiver_x_m: pl.Float32
    receiver_y_m: pl.Float32
    receiver_pressure_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    receiver_detected: pl.Boolean
    chosen: pl.Boolean = pa.Field(nullable=True)
    ends_in_pass: pl.Boolean
    is_forward_lane: pl.Boolean

    class Config(_Strict.Config):
        unique = ["match_id", "event_id", "receiver_id"]


class PressShadow(_Strict):
    """Phase 7d: outfield defenders on a press lane (7b's rule), the presser flagged."""

    match_id: pl.Int32
    event_id: pl.String
    receiver_id: pl.Int32
    player_id: pl.Int32
    is_presser: pl.Boolean
    along: pl.Float32 = pa.Field(gt=0, lt=1)
    perp_dist_m: pl.Float32 = pa.Field(ge=0)
    defender_detected: pl.Boolean
    width_measured_m: pl.Float32 = pa.Field(nullable=True, ge=0)  # ground band, pose matches
    width_full_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    width_canonical_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    projected_width_m: pl.Float32 = pa.Field(nullable=True, ge=0)

    class Config(_Strict.Config):
        unique = ["match_id", "event_id", "receiver_id", "player_id"]


class PassOpportunities(_Strict):
    """Phase 7f: one row per (opponent pass, outfield defender on the pitch at release) with
    `margin_s >= engage.intercept.store_margin_s` under any stored reach (`shadow/intercept.py`).

    `margin_s` uses the population reach from 3D (`outputs/phase7f/reach.json`); `margin_r0_s` and
    `margin_r05_s` the 0 m and 0.5 m arms. `intercepted` / `recovered`: from the next possession.
    """

    match_id: pl.Int32
    event_id: pl.String  # the pass
    player_id: pl.Int32
    team_id: pl.Int32
    period: pl.Int8 = pa.Field(isin=[1, 2])
    frame: pl.Int32 = pa.Field(ge=0)  # release
    possession_id: pl.Int32  # `frame_labels.possession_id` at release; -1 without a label
    margin_s: pl.Float32
    margin_r0_s: pl.Float32
    margin_r05_s: pl.Float32
    along: pl.Float32 = pa.Field(ge=0, le=1)
    path_m: pl.Float32 = pa.Field(ge=0)
    ball_speed: pl.Float32 = pa.Field(ge=0)
    lofted: pl.Boolean
    n_better: pl.Int16 = pa.Field(ge=0)  # detected defenders with a larger margin
    n_better_all: pl.Int16 = pa.Field(ge=0)  # any defender (D1 arm)
    detected: pl.Boolean  # at release; the primary analysis keeps detected rows only
    intercepted: pl.Boolean
    recovered: pl.Boolean
    position_group: pl.Categorical = pa.Field(nullable=True)
    phase_type: pl.Categorical

    class Config(_Strict.Config):
        unique = ["match_id", "event_id", "player_id"]


CLOSEUP_DROPS = [
    "label_mismatch",
    "no_features",
    "undetected",
    "unusable",
    "no_outcome",
    "covariate",
]


class Closeups(_FiveHz):
    """Phase 7k, pose matches: close-range moments and the defender's real body position there.

    `variant` is `3m` (primary), `2m`, `4m`, `engagement` or `3m_settle` (body 0.4 s later).
    `drop_reason` is null for kept rows. `p1..p7` and `knee` are defined in `pose/posture.py`.
    """

    match_id: pl.Int32
    variant: pl.Categorical
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    carrier_id: pl.Int32
    team_id: pl.Int32 = pa.Field(nullable=True)
    period: pl.Int8 = pa.Field(isin=[1, 2])
    possession_id: pl.Int32
    drop_reason: pl.Categorical = pa.Field(nullable=True, isin=CLOSEUP_DROPS)
    dist_carrier_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    goal_side: pl.Boolean = pa.Field(nullable=True)
    carrier_x_m: pl.Float32 = pa.Field(nullable=True)
    carrier_y_m: pl.Float32 = pa.Field(nullable=True)
    carrier_speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    carrier_advancing: pl.Boolean = pa.Field(nullable=True)
    closing_speed: pl.Float32 = pa.Field(nullable=True)
    defender_speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    n_def_between: pl.Int8 = pa.Field(nullable=True, ge=0)
    phase_type: pl.Categorical = pa.Field(nullable=True)
    position_group: pl.Categorical = pa.Field(nullable=True)
    progress_m: pl.Float32 = pa.Field(nullable=True)
    progress_truncated: pl.Boolean
    progress_before_m: pl.Float32 = pa.Field(nullable=True)
    lost_3s: pl.Boolean
    shot_10s: pl.Boolean
    p1: pl.Float32 = pa.Field(nullable=True)
    p2: pl.Float32 = pa.Field(nullable=True)
    p3: pl.Float32 = pa.Field(nullable=True)
    p4: pl.Float32 = pa.Field(nullable=True)
    p5: pl.Float32 = pa.Field(nullable=True)
    p6: pl.Float32 = pa.Field(nullable=True)
    p7: pl.Float32 = pa.Field(nullable=True)
    knee: pl.Float32 = pa.Field(nullable=True)
    placebo_id: pl.Int32 = pa.Field(nullable=True)
    placebo_dist_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    placebo_p2: pl.Float32 = pa.Field(nullable=True)
    placebo_p3: pl.Float32 = pa.Field(nullable=True)
    placebo_p7: pl.Float32 = pa.Field(nullable=True)

    class Config(_FiveHz.Config):
        unique = ["match_id", "variant", "frame", "player_id"]


class BehaviourUnits(_FiveHz):
    """Phase 7j, family E at `f0`: 7c's kept engagements with the behaviours."""

    match_id: pl.Int32
    event_id: pl.String
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    team_id: pl.Int32
    possession_id: pl.Int32
    subtype: pl.Categorical
    position_group: pl.Categorical = pa.Field(nullable=True)
    phase_type: pl.Categorical = pa.Field(nullable=True)
    progress_m: pl.Float32 = pa.Field(nullable=True)
    progress_3s_m: pl.Float32 = pa.Field(nullable=True)
    progress_8s_m: pl.Float32 = pa.Field(nullable=True)
    progress_before_m: pl.Float32 = pa.Field(nullable=True)
    lost_3s: pl.Boolean
    shot_10s: pl.Boolean
    dist_carrier_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    goal_side: pl.Boolean = pa.Field(nullable=True)
    carrier_x_m: pl.Float32 = pa.Field(nullable=True)
    carrier_y_m: pl.Float32 = pa.Field(nullable=True)
    carrier_speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    carrier_detected: pl.Boolean = pa.Field(nullable=True)
    closing_speed: pl.Float32 = pa.Field(nullable=True)
    n_def_between: pl.Int8 = pa.Field(nullable=True, ge=0)
    defender_speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    e2: pl.Float32 = pa.Field(nullable=True)
    e4: pl.Float32 = pa.Field(nullable=True)
    cover_dist_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    n_within_3: pl.Int8 = pa.Field(nullable=True, ge=0)
    n_within_5: pl.Int8 = pa.Field(nullable=True, ge=0)
    n_within_8: pl.Int8 = pa.Field(nullable=True, ge=0)
    e7: pl.Boolean = pa.Field(nullable=True)
    facing_cos: pl.Float32 = pa.Field(nullable=True, ge=-1, le=1)
    placebo_facing_cos: pl.Float32 = pa.Field(nullable=True, ge=-1, le=1)
    placebo_dist_m: pl.Float32 = pa.Field(nullable=True, ge=0)

    class Config(_FiveHz.Config):
        unique = ["match_id", "event_id"]


class ArrivalUnits(_FiveHz):
    """Phase 7j, E3: engagements at arrival (first frame within `behaviour.arrival_m`)."""

    match_id: pl.Int32
    event_id: pl.String
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    team_id: pl.Int32 = pa.Field(nullable=True)
    possession_id: pl.Int32
    subtype: pl.Categorical
    position_group: pl.Categorical = pa.Field(nullable=True)
    phase_type: pl.Categorical = pa.Field(nullable=True)
    progress_m: pl.Float32 = pa.Field(nullable=True)
    progress_before_m: pl.Float32 = pa.Field(nullable=True)
    lost_3s: pl.Boolean
    shot_10s: pl.Boolean
    dist_carrier_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    goal_side: pl.Boolean = pa.Field(nullable=True)
    carrier_x_m: pl.Float32 = pa.Field(nullable=True)
    carrier_y_m: pl.Float32 = pa.Field(nullable=True)
    carrier_speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    closing_speed: pl.Float32 = pa.Field(nullable=True)
    n_def_between: pl.Int8 = pa.Field(nullable=True, ge=0)
    defender_speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    e3: pl.Float32 = pa.Field(nullable=True)
    placebo_e3: pl.Float32 = pa.Field(nullable=True)
    placebo_dist_m: pl.Float32 = pa.Field(nullable=True, ge=0)

    class Config(_FiveHz.Config):
        unique = ["match_id", "event_id"]


class RunUnits(_FiveHz):
    """Phase 7j, family R: off-ball runs and the responsible defender (nearest at `f0`)."""

    match_id: pl.Int32
    event_id: pl.String
    frame: pl.Int32 = pa.Field(ge=0)
    runner_id: pl.Int32
    player_id: pl.Int32  # the responsible defender
    team_id: pl.Int32
    possession_id: pl.Int32
    subtype: pl.Categorical = pa.Field(nullable=True)
    position_group: pl.Categorical = pa.Field(nullable=True)
    phase_type: pl.Categorical = pa.Field(nullable=True)
    duration_s: pl.Float32 = pa.Field(ge=0)
    targeted: pl.Boolean
    received: pl.Boolean
    dangerous: pl.Boolean
    shot_10s: pl.Boolean
    progress_before_m: pl.Float32 = pa.Field(nullable=True)
    runner_x_m: pl.Float32
    runner_y_m: pl.Float32
    dist_start_m: pl.Float32 = pa.Field(ge=0)
    defender_speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    runner_speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    goal_side_at_f0: pl.Boolean
    r1: pl.Float32 = pa.Field(nullable=True)
    r2: pl.Boolean = pa.Field(nullable=True)
    r3: pl.Float32 = pa.Field(nullable=True, ge=0)
    r1_short: pl.Float32 = pa.Field(nullable=True)
    r2_short: pl.Boolean = pa.Field(nullable=True)
    r3_short: pl.Float32 = pa.Field(nullable=True, ge=0)
    r1_long: pl.Float32 = pa.Field(nullable=True)
    r2_long: pl.Boolean = pa.Field(nullable=True)
    r3_long: pl.Float32 = pa.Field(nullable=True, ge=0)

    class Config(_FiveHz.Config):
        unique = ["match_id", "event_id"]


class SpaceFrames(_Strict):
    """Phase 7i, per 2 Hz frame: the dangerous space the attack controls (`space/control.py`)."""

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    possession_id: pl.Int32
    exposure: pl.Float32 = pa.Field(ge=0)
    exposure_body: pl.Float32 = pa.Field(ge=0)
    exposure_body_measured: pl.Float32 = pa.Field(nullable=True, ge=0)
    ball_danger: pl.Float32 = pa.Field(ge=0, le=1)
    shot_10s: pl.Boolean
    n_detected: pl.Int8 = pa.Field(ge=0)

    class Config(_Strict.Config):
        unique = ["match_id", "frame"]


class SpaceValues(_Strict):
    """Phase 7i, per 2 Hz frame and outfield defender: value over the ghost and remove-one."""

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    player_id: pl.Int32
    team_id: pl.Int32
    detected: pl.Boolean
    position_group: pl.Categorical = pa.Field(nullable=True)
    remove_one: pl.Float32
    dsv: pl.Float32
    dsv_body: pl.Float32
    ghost_error_m: pl.Float32 = pa.Field(ge=0)
    responsible: pl.Boolean

    class Config(_Strict.Config):
        unique = ["match_id", "frame", "player_id"]


class Reactions(_Strict):
    """Phase 7g, one row per (kept pass, outfield defender detected in the window): latencies."""

    match_id: pl.Int32
    event_id: pl.String  # the pass
    player_id: pl.Int32
    team_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)  # release
    possession_id: pl.Int32
    position_group: pl.Categorical = pa.Field(nullable=True)
    dist_target_m: pl.Float32 = pa.Field(ge=0)
    speed: pl.Float32 = pa.Field(nullable=True, ge=0)
    latency_s: pl.Float32 = pa.Field(ge=0)
    censored: pl.Boolean
    latency_low_dv_s: pl.Float32 = pa.Field(ge=0)
    latency_high_dv_s: pl.Float32 = pa.Field(ge=0)
    latency_ball_s: pl.Float32 = pa.Field(nullable=True, ge=0)
    latency_pre_s: pl.Float32 = pa.Field(nullable=True, ge=0)
    censored_pre: pl.Boolean = pa.Field(nullable=True)
    latency_3d_s: pl.Float32 = pa.Field(nullable=True, ge=0)
    censored_3d: pl.Boolean = pa.Field(nullable=True)

    class Config(_Strict.Config):
        unique = ["match_id", "event_id", "player_id"]


class HeadScans(_Strict):
    """Phase 7h, one row per (kept pass, on-pitch outfield defender near the ball, usable head)."""

    match_id: pl.Int32
    event_id: pl.String  # the pass
    player_id: pl.Int32
    team_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)  # release
    possession_id: pl.Int32
    position_group: pl.Categorical = pa.Field(nullable=True)
    dist_ball_m: pl.Float32 = pa.Field(ge=0)
    head_share: pl.Float32 = pa.Field(ge=0, le=1)
    scans: pl.Int16 = pa.Field(ge=0)
    scans_early: pl.Int16 = pa.Field(nullable=True, ge=0)  # -8 to -4 s
    scans_low: pl.Int16 = pa.Field(ge=0)
    scans_high: pl.Int16 = pa.Field(ge=0)
    off_ball_share: pl.Float32 = pa.Field(ge=0, le=1)
    angle_head: pl.Float32 = pa.Field(ge=0)
    torso_swings: pl.Int16 = pa.Field(nullable=True, ge=0)
    neck_swings: pl.Int16 = pa.Field(nullable=True, ge=0)
    angle_torso: pl.Float32 = pa.Field(nullable=True, ge=0)

    class Config(_Strict.Config):
        unique = ["match_id", "event_id", "player_id"]


class BacklineMoments(_Strict):
    """Phase 7m, 1 Hz: the line with the ball in front of it. Shape is null unless `measured`."""

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    team_id: pl.Int32  # defending
    attacking_team_id: pl.Int32
    possession_id: pl.Int32
    measured: pl.Boolean  # every line player detected
    n_detected: pl.Int16 = pa.Field(ge=0)
    line_n: pl.Int16 = pa.Field(ge=3, le=5)
    ball_depth_m: pl.Float32
    ball_y_abs_m: pl.Float32 = pa.Field(ge=0)
    height_m: pl.Float32 = pa.Field(nullable=True)
    stagger_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    max_gap_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    to_mid_m: pl.Float32 = pa.Field(nullable=True)
    att_height_m: pl.Float32 = pa.Field(nullable=True)
    att_stagger_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    att_max_gap_m: pl.Float32 = pa.Field(nullable=True, ge=0)
    att_to_mid_m: pl.Float32 = pa.Field(nullable=True)
    nearest_id: pl.Int32
    nearest_mirror_id: pl.Int32
    break_5s: pl.Boolean
    break_3s: pl.Boolean
    break_8s: pl.Boolean
    break_5s_m0: pl.Boolean
    break_5s_m3: pl.Boolean
    shot_10s: pl.Boolean

    class Config(_Strict.Config):
        unique = ["match_id", "frame", "team_id"]


class BacklineBreaks(_Strict):
    """Phase 7m: one row per line break; the defender nearest in y to the ball and its mirror."""

    match_id: pl.Int32
    frame: pl.Int32 = pa.Field(ge=0)
    team_id: pl.Int32  # defending
    attacking_team_id: pl.Int32
    possession_id: pl.Int32
    responsible_id: pl.Int32
    mirror_id: pl.Int32

    class Config(_Strict.Config):
        unique = ["match_id", "frame", "team_id"]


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
    "passes": Passes,
    "pass_defender_features": PassDefenderFeatures,
    "pass_model_table": PassModelTable,
    "delta_v": DeltaV,
    "surrogate_features": SurrogateFeatures,
    "surrogate_train": SurrogateTrain,
    "surrogate_pred": SurrogatePred,
    "cover_lanes": CoverLanes,
    "cover_shadow": CoverShadow,
    "cover_exposure": CoverExposure,
    "engagements": Engagements,
    "press_lanes": PressLanes,
    "press_shadow": PressShadow,
    "pass_opportunities": PassOpportunities,
    "closeups": Closeups,
    "behaviour_units": BehaviourUnits,
    "arrival_units": ArrivalUnits,
    "run_units": RunUnits,
    "space_frames": SpaceFrames,
    "space_values": SpaceValues,
    "reactions": Reactions,
    "head_scans": HeadScans,
    "backline_moments": BacklineMoments,
    "backline_breaks": BacklineBreaks,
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
