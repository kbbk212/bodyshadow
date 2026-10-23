"""Pass opportunities and interceptions (phase 7f, `docs/phase7f_analysis_plan.md` §1).

For every kept opponent pass (Phase 4a's `extract_passes`): the release frame (the tracked ball
nearest the passer within `engage.intercept.release_window_frames` of the event's `frame_end`), the
ball speed, the **intended path** from the ball to the receiver's tracked position extrapolated by
their velocity over the ball's travel time (never the provider's reception point, O13), and whether
it is lofted (tracked ball z only, O10).

For every outfield defender on the pitch and detected at release, the **margin**: the best, over a
grid of path points, of the ball's arrival time minus the defender's (Phase 4a's motion rule:
`reaction_s + max(0, d - reach) / v_max`). Positive = the defender can get there first. Distances
and times are rotation-invariant, so positions stay in the raw pitch frame.

`label_next` attaches the next `player_possession` to every pass, so an interception is credited to
the player who starts it.
"""

import numpy as np
import polars as pl

from bodyshadow.config import Config

CM_PER_M = 100.0
FLIGHT_CAP_S = 3.0  # ball z for the lofted flag is never read beyond this (4a's MAX_FLIGHT_S)
LABEL_COLS = ("next_start_type", "next_player_id", "next_frame_start")
TARGET_GUARD = ("targeted_x_reception_cm", "targeted_y_reception_cm")


def assert_no_reception_point(columns) -> None:
    """The provider's reception point is outcome-conditioned (O13): it never enters a path."""
    bad = [c for c in columns if c in TARGET_GUARD]
    if bad:
        raise ValueError(f"outcome-conditioned reception point used (O13): {bad}")


def label_next(events: pl.DataFrame) -> pl.DataFrame:
    """Per `player_possession` event: the next possession's start type, player and start frame."""
    poss = (
        events.filter(pl.col("event_type").cast(pl.String) == "player_possession")
        .sort("period", "event_index")
        .select(
            "event_id",
            "period",
            pl.col("start_type").cast(pl.String).shift(-1).over("period").alias("next_start_type"),
            pl.col("player_id").shift(-1).over("period").alias("next_player_id"),
            pl.col("frame_start").shift(-1).over("period").alias("next_frame_start"),
        )
    )
    return poss.select("event_id", *LABEL_COLS)


def release_frames(
    passes: pl.DataFrame, ball: pl.DataFrame, track: pl.DataFrame, window: int
) -> pl.DataFrame:
    """`pass_id, release`: ball nearest the passer within +/- `window` of `frame_event`."""
    cand = (
        passes.select("pass_id", "passer_id", "frame_event")
        .with_columns(
            pl.int_ranges(
                pl.col("frame_event") - window, pl.col("frame_event") + window + 1, dtype=pl.Int32
            ).alias("frame")
        )
        .explode("frame", empty_as_null=True)
    )
    d = (
        cand.join(
            ball.select("frame", pl.col("x_cm").alias("bx"), pl.col("y_cm").alias("by")), on="frame"
        )
        .join(
            track.select("frame", pl.col("player_id").alias("passer_id"), "x_cm", "y_cm"),
            on=["frame", "passer_id"],
        )
        .drop_nulls(["bx", "by", "x_cm", "y_cm"])
        .with_columns(
            (
                (pl.col("bx") - pl.col("x_cm")).cast(pl.Float32) ** 2
                + (pl.col("by") - pl.col("y_cm")).cast(pl.Float32) ** 2
            ).alias("d2")
        )
    )
    return (
        d.sort("d2", "frame")
        .group_by("pass_id", maintain_order=True)
        .first()
        .select("pass_id", pl.col("frame").alias("release"))
    )


class Frames:
    """Raw positions by frame for one match: ball `(x, y, z)` and players `(x, y, detected)`."""

    def __init__(self, ball: pl.DataFrame, track: pl.DataFrame):
        b = ball.drop_nulls(["x_cm", "y_cm"])
        self.ball = {
            int(f): (x / CM_PER_M, y / CM_PER_M, (np.nan if z is None else z / CM_PER_M))
            for f, x, y, z in b.select("frame", "x_cm", "y_cm", "z_cm").iter_rows()
        }
        t = track.drop_nulls(["x_cm", "y_cm"])
        self.players: dict[int, dict[int, tuple[float, float, bool]]] = {}
        for f, p, x, y, det in t.select(
            "frame", "player_id", "x_cm", "y_cm", "is_detected"
        ).iter_rows():
            self.players.setdefault(int(f), {})[int(p)] = (x / CM_PER_M, y / CM_PER_M, bool(det))

    def player(self, frame: int, pid: int) -> tuple[float, float, bool] | None:
        return self.players.get(frame, {}).get(pid)


def pass_geometry(row: dict, fr: Frames, cfg: Config) -> dict | None:
    """Ball at release, speed, intended path end, length, travel time and the lofted flag.

    None (with `reason`) when the pass cannot be measured: no ball, speed below the floor, no
    receiver position, or a length outside the 4a bounds.
    """
    ic, pb, fps = cfg.engage.intercept, cfg.passblock, int(cfg.data.tracking_fps)
    r = int(row["release"])
    b0 = fr.ball.get(r)
    k = int(round(float(ic.speed_window_s) * fps))
    b1 = fr.ball.get(r + k)
    if b0 is None or b1 is None:
        return {"reason": "ball_missing"}
    speed = float(np.hypot(b1[0] - b0[0], b1[1] - b0[1])) / (k / fps)
    if speed < float(ic.min_speed_mps):
        return {"reason": "slow"}
    rec = fr.player(r, int(row["receiver_id"]))
    if rec is None:
        return {"reason": "receiver_missing"}
    j = int(ic.receiver_velocity_frames)
    a, c = fr.player(r - j, int(row["receiver_id"])), fr.player(r + j, int(row["receiver_id"]))
    v = (
        np.zeros(2)
        if a is None or c is None
        else np.array([c[0] - a[0], c[1] - a[1]]) / (2 * j / fps)
    )
    B = np.array(b0[:2])
    R = np.array(rec[:2])
    end = R
    for _ in range(2):  # predicted position = receiver + velocity x travel time, iterated once
        t_flight = float(np.linalg.norm(end - B)) / speed
        end = R + v * t_flight
    length = float(np.linalg.norm(end - B))
    if not float(pb.min_pass_length_m) <= length <= float(pb.max_pass_length_m):
        return {"reason": "length"}
    t_flight = length / speed
    n_z = max(1, int(np.ceil(float(ic.lofted_share) * min(t_flight, FLIGHT_CAP_S) * fps)))
    zs = [fr.ball[f][2] for f in range(r, r + n_z + 1) if f in fr.ball]
    zs = [z for z in zs if np.isfinite(z)]
    lofted = bool(zs) and max(zs) > float(pb.lofted_z_m)
    return {
        "B": B,
        "end": end,
        "speed": speed,
        "length": length,
        "t_flight": t_flight,
        "lofted": lofted,
        "reason": None,
    }


def margins(geom: dict, def_xy: np.ndarray, reaches, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """`(margin (D, len(reaches)), along (D,))`: the best ball-minus-defender time over the path.

    `along` is the fraction of the path at the best point under the first reach.
    """
    pb, step = cfg.passblock, float(cfg.engage.intercept.path_step_m)
    B, E = geom["B"], geom["end"]
    n = max(2, int(np.ceil(geom["length"] / step)) + 1)
    s = np.linspace(0.0, 1.0, n)
    P = B[None, :] + s[:, None] * (E - B)[None, :]  # (G, 2)
    t_ball = s * geom["length"] / geom["speed"]  # (G,)
    dist = np.linalg.norm(def_xy[:, None, :] - P[None, :, :], axis=2)  # (D, G)
    out = np.empty((def_xy.shape[0], len(reaches)), dtype=np.float32)
    along = np.zeros(def_xy.shape[0], dtype=np.float32)
    for i, reach in enumerate(reaches):
        t_def = float(pb.reaction_s) + np.maximum(dist - float(reach), 0.0) / float(pb.v_max_mps)
        m = t_ball[None, :] - t_def
        out[:, i] = m.max(axis=1)
        if i == 0:
            along = s[m.argmax(axis=1)].astype(np.float32)
    return out, along
