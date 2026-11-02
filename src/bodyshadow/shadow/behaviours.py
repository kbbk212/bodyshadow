"""The behaviours of good defending (phase 7j, `docs/phase7j_analysis_plan.md` §1-2).

Family E is measured at an engagement's unit frame `f0` (E3 at arrival, the first frame within
`behaviour.arrival_m` of the carrier), family R over the first `behaviour.run_window_s` of an
off-ball run. Everything comes from tracking; nothing read here happens after the unit's frame,
except family R's window, which stops at the window's end.

Positions are normalised to the attacking team (the defending goal's centre at +x), so the goal-side
rules hold for both attack directions and both halves. Provider run fields are outcomes only.
"""

import numpy as np
import polars as pl

from bodyshadow.config import Config

CM_PER_M = 100.0
TEAM_KEYS = ["frame", "team_id"]


def goal_dist(x: pl.Expr, y: pl.Expr, half_len: float) -> pl.Expr:
    return ((x - half_len) ** 2 + y**2).sqrt()


def engagement_geometry(units: pl.DataFrame, half_len: float) -> pl.DataFrame:
    """Add `e2` and `e7` to units carrying `ex, ey, carrier_x_m, carrier_y_m`."""
    cx, cy = pl.col("carrier_x_m"), pl.col("carrier_y_m")
    gx, gy = half_len - cx, -cy
    dx, dy = pl.col("ex") - cx, pl.col("ey") - cy
    norm = (gx**2 + gy**2).sqrt() * (dx**2 + dy**2).sqrt()
    return units.with_columns(
        pl.when(norm > 0).then((gx * dx + gy * dy) / norm).alias("e2"),
        (pl.col("ey").abs() < cy.abs()).alias("e7"),
    )


def team_context(units: pl.DataFrame, feats: pl.DataFrame, half_len: float) -> pl.DataFrame:
    """`event_id, n_within_3, n_within_5, n_within_8, cover_dist_m` for each unit.

    `units` has `event_id, frame, player_id, team_id, ex, ey, carrier_x_m, carrier_y_m`; `feats` the
    defending side's rows (`frame, player_id, team_id, x_m, y_m`; keepers are never rows). A
    teammate counts as cover when closer to the goal than the engager; `cover_dist_m`: the nearest.
    """
    j = units.select(
        "event_id",
        "frame",
        pl.col("player_id").alias("me"),
        "team_id",
        "ex",
        "ey",
        "carrier_x_m",
        "carrier_y_m",
    ).join(feats.select("frame", "player_id", "team_id", "x_m", "y_m"), on=TEAM_KEYS, how="inner")
    d_car = (
        (pl.col("x_m") - pl.col("carrier_x_m")) ** 2 + (pl.col("y_m") - pl.col("carrier_y_m")) ** 2
    ).sqrt()
    d_me = ((pl.col("x_m") - pl.col("ex")) ** 2 + (pl.col("y_m") - pl.col("ey")) ** 2).sqrt()
    behind = goal_dist(pl.col("x_m"), pl.col("y_m"), half_len) < goal_dist(
        pl.col("ex"), pl.col("ey"), half_len
    )
    is_cover = (pl.col("player_id") != pl.col("me")) & behind
    return j.group_by("event_id").agg(
        (d_car <= 3.0).sum().cast(pl.Int8).alias("n_within_3"),
        (d_car <= 5.0).sum().cast(pl.Int8).alias("n_within_5"),
        (d_car <= 8.0).sum().cast(pl.Int8).alias("n_within_8"),
        d_me.filter(is_cover).min().cast(pl.Float32).alias("cover_dist_m"),
    )


def first_within(
    eng: pl.DataFrame, track5: pl.DataFrame, within_m: float, step: int
) -> pl.DataFrame:
    """`event_id, frame`: first `step` frame in `[frame, frame_end]` within `within_m` of it."""
    t = track5.drop_nulls(["x_cm", "y_cm"])
    r = (
        eng.select("event_id", "frame", "frame_end", "player_id", "carrier_id")
        .with_columns(
            pl.int_ranges(pl.col("frame"), pl.col("frame_end") + 1, step, dtype=pl.Int32).alias("f")
        )
        .explode("f", empty_as_null=True)
        .drop_nulls("f")
        .join(
            t.select(pl.col("frame").alias("f"), "player_id", "x_cm", "y_cm"), on=["f", "player_id"]
        )
        .join(
            t.select(
                pl.col("frame").alias("f"),
                pl.col("player_id").alias("carrier_id"),
                pl.col("x_cm").alias("cx"),
                pl.col("y_cm").alias("cy"),
            ),
            on=["f", "carrier_id"],
        )
    )
    d = (
        (pl.col("x_cm") - pl.col("cx")).cast(pl.Float32) ** 2
        + (pl.col("y_cm") - pl.col("cy")).cast(pl.Float32) ** 2
    ).sqrt() / CM_PER_M
    return (
        r.filter(d <= within_m)
        .sort("f")
        .group_by("event_id", maintain_order=True)
        .first()
        .select("event_id", pl.col("f").cast(pl.Int32).alias("frame"))
    )


# --------------------------------------------------------------------------- family R


class TrackArrays:
    """Tracking on one dense frame axis per player: positions (m), velocity, detection."""

    def __init__(self, kin: pl.DataFrame):
        first, last = int(kin["frame"].min()), int(kin["frame"].max())
        self.first, self.n = first, last - first + 1
        self.p: dict[int, dict[str, np.ndarray]] = {}
        for (pid,), g in kin.group_by("player_id"):
            i = g["frame"].to_numpy() - first
            d = {c: np.full(self.n, np.nan, dtype=np.float32) for c in ("x", "y", "vx", "vy")}
            for c in d:
                d[c][i] = g[c].cast(pl.Float32).fill_null(np.nan).to_numpy()
            det = np.zeros(self.n, bool)
            det[i] = g["is_detected"].fill_null(False).to_numpy()
            d["det"] = det
            self.p[int(pid)] = d

    def at(self, pid: int, frame: int) -> tuple[float, float] | None:
        d, i = self.p.get(pid), frame - self.first
        if d is None or not 0 <= i < self.n or not np.isfinite(d["x"][i]):
            return None
        return float(d["x"][i]), float(d["y"][i])


def onset_time(along: np.ndarray, dt: float, threshold: float, hold_frames: int) -> float:
    """Seconds until `along` reaches `threshold` and holds `hold_frames`; the window if never."""
    ok = np.nan_to_num(along, nan=-np.inf) >= threshold
    n = along.size
    for i in range(n):
        if ok[i : min(i + hold_frames + 1, n)].all() and i + hold_frames < n:
            return i * dt
    return (n - 1) * dt


def run_behaviours(
    ta: TrackArrays,
    runner: int,
    defender: int,
    f0: int,
    sign: float,
    half_len: float,
    window_s: float,
    cfg: Config,
) -> dict | None:
    """`r1, r2, r3` over `window_s` from `f0`; None if a position is missing at either end."""
    b, fps = cfg.behaviour, int(cfg.data.tracking_fps)
    k = int(round(window_s * fps))
    r0, r1 = ta.at(runner, f0), ta.at(runner, f0 + k)
    d0, d1 = ta.at(defender, f0), ta.at(defender, f0 + k)
    if r0 is None or r1 is None or d0 is None or d1 is None:
        return None
    gap0 = float(np.hypot(d0[0] - r0[0], d0[1] - r0[1]))
    gap1 = float(np.hypot(d1[0] - r1[0], d1[1] - r1[1]))
    u = np.array([r1[0] - r0[0], r1[1] - r0[1]], dtype=np.float64)
    norm = float(np.linalg.norm(u))
    if norm == 0:
        return None
    u /= norm
    dp, i0 = ta.p[defender], f0 - ta.first
    along = dp["vx"][i0 : i0 + k + 1] * u[0] + dp["vy"][i0 : i0 + k + 1] * u[1]
    hold = int(round(float(b.reaction_hold_s) * fps))

    def to_goal(p: tuple[float, float]) -> float:
        return float(np.hypot(sign * p[0] - half_len, sign * p[1]))

    return {
        "r1": gap1 - gap0,
        "r2": to_goal(d1) < to_goal(r1),
        "r3": onset_time(along, 1.0 / fps, float(b.reaction_mps), hold),
        "goal_side_at_f0": to_goal(d0) < to_goal(r0),
        "dist_start_m": gap0,
    }
