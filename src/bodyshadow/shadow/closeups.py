"""Close-range moments (phase 7k, `docs/phase7k_analysis_plan.md` §1, §3).

A **moment** is the first 5 Hz frame at which an outfield defender is within a distance of the ball
carrier during a `player_possession`, with no frame of that defender that close in the previous
`posture.gap_s`. It rests on tracking only, not on the provider's engagement labels: at the start of
an engagement the defender is a median 6.6 m away, and a stance at 6 m is a running body.

The negative-control outcome (`progress_before`) reads only frames **before** the moment: a body
position cannot cause the past, so an effect there means the situation is driving the association.
"""

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.shadow.engage import LabelIndex


def possession_frames(events: pl.DataFrame, step: int) -> pl.DataFrame:
    """`frame, carrier_id, attacking_team_id, period` on the grid; a shared frame goes earlier."""
    df = events.filter(
        (pl.col("event_type").cast(pl.String) == "player_possession")
        & pl.col("player_id").is_not_null()
        & pl.col("team_id").is_not_null()
    )
    first = (pl.col("frame_start") + step - 1) // step * step
    return (
        df.sort("frame_start")
        .with_columns(
            pl.int_ranges(first, pl.col("frame_end") + 1, step, dtype=pl.Int32).alias("frame")
        )
        .explode("frame", empty_as_null=True)
        .drop_nulls("frame")
        .unique("frame", keep="first", maintain_order=True)
        .select(
            "frame",
            pl.col("player_id").cast(pl.Int32).alias("carrier_id"),
            pl.col("team_id").cast(pl.Int32).alias("attacking_team_id"),
            pl.col("period").cast(pl.Int8),
        )
    )


def close_moments(
    poss: pl.DataFrame, track: pl.DataFrame, roster: pl.DataFrame, close_m: float, gap_frames: int
) -> pl.DataFrame:
    """One row per approach: `frame, player_id, carrier_id, attacking_team_id, period`.

    `track`: 5 Hz tracking (`frame, player_id, x_cm, y_cm`); `roster`: `player_id, team_id, is_gk`.
    """
    t = track.drop_nulls(["x_cm", "y_cm"]).select("frame", "player_id", "x_cm", "y_cm")
    carrier = t.select(
        "frame", pl.col("player_id").alias("carrier_id"), pl.col("x_cm").alias("cx"),
        pl.col("y_cm").alias("cy"),
    )  # fmt: skip
    dx = (pl.col("x_cm") - pl.col("cx")).cast(pl.Float32) / 100.0
    dy = (pl.col("y_cm") - pl.col("cy")).cast(pl.Float32) / 100.0
    near = (
        poss.join(carrier, on=["frame", "carrier_id"])
        .join(t, on="frame")
        .join(
            roster.select("player_id", "team_id", pl.col("is_gk").fill_null(False)), on="player_id"
        )
        .filter((pl.col("team_id") != pl.col("attacking_team_id")) & ~pl.col("is_gk"))
        .filter((dx**2 + dy**2).sqrt() <= close_m)
        .sort("player_id", "frame")
    )
    gap = pl.col("frame") - pl.col("frame").shift(1).over("player_id")
    return (
        near.filter(gap.fill_null(gap_frames + 1) > gap_frames)
        .select("frame", "player_id", "carrier_id", "attacking_team_id", "period")
        .sort("frame", "player_id")
    )


def progress_before(
    idx: LabelIndex, frames: np.ndarray, teams: np.ndarray, window_s: float, cfg: Config
) -> np.ndarray:
    """Forward ball change over `window_s` before each frame, walking back while the team holds.

    NaN when there is no earlier frame of that team, or no ball at either end.
    """
    n = int(round(float(window_s) * float(cfg.stream.subsample_hz)))
    pos = idx.pos(frames)
    out = np.full(pos.size, np.nan)
    for i, (p, team) in enumerate(zip(pos, np.asarray(teams), strict=True)):
        if p < 0 or idx.team[p] != team:
            continue
        start = max(0, p - n)
        run = idx.team[start:p][::-1] == team
        k = int(np.argmin(run)) if not run.all() else run.size
        if k == 0:
            continue
        a, b = idx.ball_x[p - k], idx.ball_x[p]
        if np.isfinite(a) and np.isfinite(b):
            out[i] = b - a
    return out


def shot_within(
    frames: np.ndarray, teams: np.ndarray, shots: pl.DataFrame, window_frames: int
) -> np.ndarray:
    """True when the attacking team shoots in `(frame, frame + window]` (`shots`: frame, team)."""
    by_team = {int(t): np.sort(g["frame"].to_numpy()) for (t,), g in shots.group_by("team_id")}
    out = np.zeros(len(frames), bool)
    for i, (f, t) in enumerate(zip(frames, teams, strict=True)):
        s = by_team.get(int(t))
        if s is not None:
            j = np.searchsorted(s, f, side="right")
            out[i] = j < s.size and s[j] <= f + window_frames
    return out
