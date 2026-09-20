"""Pass extraction from the dynamic events, with release-frame refinement (phase 4a).

A pass is an `events` row with `event_type == "player_possession"` and `end_type == "pass"`;
`frame_end` is the release on the 10 fps clock. Everything selective happens here and is counted,
so `docs/phase4_data.md` can show the funnel: outcome, receiver, restarts, extrapolation, length.

**Events are already attack-normalised by the provider** (Phase 0 q05: rotation, not mirror — the
event end sits a median 0.00 m from the tracked passer under rotation and 1.36 m under mirror), so
they are never put through `coords.normalise_direction`. Tracking and pose are raw and *are*
normalised, per pass, by its attacking team's direction.

Phase 0 q05 also found the event clock runs 2 frames ahead of the tracked ball in every match;
`refine_release_frame` searches the 25 fps pose-file ball around the event frame for the instant
the ball actually leaves the passer, so that offset is measured per pass rather than assumed.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from bodyshadow.config import Config

# Exhaustive by design: an unseen `pass_outcome` label raises rather than being silently dropped.
OUTCOME_MAP: dict[str, int | None] = {"successful": 1, "unsuccessful": 0, "offside": None}
RESTART_WORDS = ("throw_in", "corner", "free_kick", "goal_kick", "kick_off", "penalty")
POSE_PER_TRACKING = 2.5  # 25 fps pose clock vs the 10 fps event/tracking clock
FLIGHT_SHARE = 0.6  # ball z is read over the first 60 % of the flight for the lofted test
V_PASS_WINDOW_S = 0.2  # median ball speed over this window after release
MIN_V_PASS_MPS = 1.0  # below this the "pass" is a touch: keep the row, flag the speed as unusable
MAX_FLIGHT_S = 3.0  # a 60 m pass at 20 m/s; caps the flight window when the speed is unusable


@dataclass(frozen=True)
class PassFunnel:
    """How many passes survive each filter, in order — the table in `docs/phase4_data.md`."""

    match_id: int
    counts: dict[str, int]

    def to_frame(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "match_id": pl.Series([self.match_id] * len(self.counts), dtype=pl.Int32),
                "step": pl.Series(list(self.counts), dtype=pl.String),
                "passes": pl.Series(list(self.counts.values()), dtype=pl.Int32),
            }
        )


def is_restart() -> pl.Expr:
    """A pass that starts play again after a stoppage: the defensive shape is not comparable."""
    start = pl.col("start_type").cast(pl.String).fill_null("")
    return pl.col("game_interruption_before").is_not_null() | pl.any_horizontal(
        [start.str.contains(word) for word in RESTART_WORDS]
    )


def outcome_expr() -> pl.Expr:
    """`completed` as Int8, with null for the labels `OUTCOME_MAP` drops."""
    label = pl.col("pass_outcome").cast(pl.String)
    mapped = pl.when(label.is_null()).then(None)
    for name, value in OUTCOME_MAP.items():
        mapped = mapped.when(label == name).then(pl.lit(value, dtype=pl.Int8))
    return mapped.otherwise(pl.lit(-1, dtype=pl.Int8))  # -1 marks an unknown label; checked below


def check_outcomes(events: pl.DataFrame) -> None:
    labels = set(events["pass_outcome"].cast(pl.String).drop_nulls().unique().to_list())
    unknown = sorted(labels - set(OUTCOME_MAP))
    if unknown:
        raise ValueError(f"unmapped pass_outcome labels {unknown}; extend passes.OUTCOME_MAP")


def extract_passes(events: pl.DataFrame, phases: pl.DataFrame, cfg: Config) -> tuple:
    """`(passes, funnel)` — every pass event that survives the pose-independent filters.

    The filters are exactly `passblock.drop_outcomes`, receiver known, restarts, and SkillCorner's
    `fully_extrapolated`. Pass length is checked later, once the tracked ball and the receiver's
    position at release are known: the event's `pass_distance` is kept only as a cross-check.
    """
    pb = cfg.passblock
    counts: dict[str, int] = {}
    df = events.filter(
        (pl.col("event_type").cast(pl.String) == "player_possession")
        & (pl.col("end_type").cast(pl.String) == "pass")
    )
    counts["pass_events"] = df.height
    check_outcomes(df)

    dropped = {str(name) for name in pb.drop_outcomes}
    df = df.filter(~pl.col("pass_outcome").cast(pl.String).is_in(list(dropped)))
    df = df.with_columns(outcome_expr().alias("completed"))
    df = df.filter(pl.col("completed") >= 0)
    counts["outcome_known"] = df.height

    df = df.filter(pl.col("player_targeted_id").is_not_null())
    counts["receiver_known"] = df.height

    if bool(pb.drop_restarts):
        df = df.filter(~is_restart())
        counts["not_restart"] = df.height
    if bool(pb.drop_fully_extrapolated):
        df = df.filter(~pl.col("fully_extrapolated").fill_null(False))
        counts["not_fully_extrapolated"] = df.height

    phase_cols = phases.select(
        "phase_index", "period", pl.col("phase_type").cast(pl.String).alias("phase_type")
    )
    out = (
        df.join(phase_cols, on=["phase_index", "period"], how="left")
        .select(
            "match_id",
            pl.col("event_id").alias("pass_id"),
            pl.col("phase_index").alias("possession_id"),
            "period",
            pl.col("frame_end").alias("frame_event"),
            pl.col("player_id").alias("passer_id"),
            "team_id",
            pl.col("player_targeted_id").alias("receiver_id"),
            "completed",
            pl.col("pass_outcome").cast(pl.String).alias("outcome_raw"),
            "high_pass",
            pl.col("xpass_completion").alias("xpass_sc"),
            "is_pass_reception_matched",
            pl.col("pass_distance_m").alias("event_pass_distance_m"),
            pl.col("phase_type").fill_null("unknown"),
        )
        .sort("frame_event")
    )
    return out, PassFunnel(match_id=int(events["match_id"][0]), counts=counts)


def refine_release_frame(
    frame_event: int,
    pose_frames: np.ndarray,
    ball_xy: np.ndarray,
    passer_xy: np.ndarray,
    window: int,
) -> tuple[int, bool]:
    """The pose frame at which the ball leaves the passer: `(pose_frame, refined)`.

    Searched within `±window` pose frames of `2.5 · frame_event`. The release is the frame whose
    *following* step is the fastest in the window and from which ball-to-passer distance starts to
    grow — the last instant the ball is still at the foot. If no such frame exists (ball or passer
    missing, or a touch rather than a kick) the nominal frame is returned with `refined = False`,
    and the caller keeps the flag.
    """
    nominal = int(round(frame_event * POSE_PER_TRACKING))
    lo, hi = nominal - int(window), nominal + int(window)
    sel = np.flatnonzero((pose_frames >= lo) & (pose_frames <= hi))
    if sel.size < 3:
        return nominal, False
    frames = pose_frames[sel]
    ball = ball_xy[sel]
    passer = passer_xy[sel]
    if not (np.isfinite(ball).all() and np.isfinite(passer).all()):
        return nominal, False

    # forward differences: the release is the last frame at which the ball is still at the foot,
    # so the pose taken there is the pose that shaped the pass
    speed = np.full(frames.size, np.nan, dtype=np.float32)
    speed[:-1] = np.linalg.norm(np.diff(ball, axis=0), axis=1)
    gap = np.linalg.norm(ball - passer, axis=1)
    growing = np.empty(frames.size, dtype=bool)
    growing[:-1] = np.diff(gap) > 0
    growing[-1] = False
    candidates = np.flatnonzero(growing & np.isfinite(speed))
    if candidates.size == 0:
        return nominal, False
    best = candidates[np.argmax(speed[candidates])]
    return int(frames[best]), True


def pass_speed(ball_xy: np.ndarray, pose_fps: int) -> float:
    """Median ball speed (m/s) over `V_PASS_WINDOW_S` after the release, from consecutive frames."""
    n = max(int(V_PASS_WINDOW_S * pose_fps), 2)
    track = ball_xy[: n + 1]
    if track.shape[0] < 2 or not np.isfinite(track).all():
        return float("nan")
    step = np.linalg.norm(np.diff(track, axis=0), axis=1) * pose_fps
    return float(np.median(step))


def flight_window(after: np.ndarray, length_m: float, v_pass: float, fps: int) -> np.ndarray:
    """The ball rows covering this pass's flight, from `after` (the ball for the rest of the half).

    Without this bound, "the ball's peak height during the flight" silently becomes "the ball's
    peak height during the remainder of the match", which is over a crossbar sooner or later for
    every pass. The flight lasts about `length / speed`; where the speed is unusable we fall back
    to `MAX_FLIGHT_S`, and we always keep at least two frames so a speed can still be taken.
    """
    if np.isfinite(v_pass) and v_pass > MIN_V_PASS_MPS:
        seconds = min(length_m / v_pass, MAX_FLIGHT_S)
    else:
        seconds = MAX_FLIGHT_S
    return after[: max(int(np.ceil(seconds * fps)), 2)]


def height_class(high_pass: bool | None, ball_z: np.ndarray | None, cfg: Config) -> tuple[str, str]:
    """`(height_class, height_source)` from the **measured ball flight**, never the event flag.

    The provider's `high_pass` flag is outcome-conditioned and must not be used (found 20 Sep 2026,
    phase 4b): it is set on 1,447 of 1,523 successful passes and on **none** of the 313
    unsuccessful ones, so "`high_pass` is not null" is very nearly the completion label. Reading it
    would leak the answer into the model, and — worse — into `height_band`, which decides the
    height window the defender's body is measured in, confounding the body measurement itself with
    the outcome.

    So the class comes from the tracked ball's own z over the early flight, which exists for every
    pass either way. `high_pass` is accepted only to be ignored, and is kept in `passes` as a
    reported column. Where z is missing the pass is called `ground` (the majority class) and the
    source is recorded so the share can be reported.
    """
    if ball_z is not None and ball_z.size and np.isfinite(ball_z).any():
        window = ball_z[: max(int(np.ceil(ball_z.size * FLIGHT_SHARE)), 1)]
        peak = float(np.nanmax(window))
        return ("lofted" if peak > float(cfg.passblock.lofted_z_m) else "ground"), "ball_z"
    return "ground", "default"


def height_band(height: str, cfg: Config) -> tuple[float, float]:
    """The height band the lane width is measured in: a ground pass ignores raised arms."""
    band = cfg.passblock.lofted_band_m if height == "lofted" else cfg.passblock.ground_band_m
    return (float(band[0]), float(band[1]))
