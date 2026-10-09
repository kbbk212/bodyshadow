"""Velocity, acceleration and heading from 2D tracking positions (phase 6a step A).

Savitzky-Golay derivatives (`deriv=1, 2`), centred, so there is no lag: the window is
`surrogate.deriv_window_s` rounded to the nearest odd number of frames at the source rate (at
least 5, the smallest window a quadratic second derivative can use). Derivatives are taken inside
**runs** — consecutive frames of one player in one period with a position — never across a gap,
a substitution or the half-time break; a run shorter than the window gets NaN.

Heading `psi = atan2(v_y, v_x)` is only meaningful while the player moves: below
`surrogate.heading_min_speed_mps` it is undefined, so the last reliable heading is carried forward
for up to `surrogate.heading_hold_s` inside the run, then NaN. `heading_valid` is true only on the
frames where the speed itself clears the threshold (a held heading is not an observation).

Everything is computed in the provider's raw pitch frame. Normalising to the attacking direction is
a 180 degree rotation (`io/coords.py`): positions, velocities, accelerations and the heading vector
all flip sign together, while speed and the longitudinal/lateral split are unchanged.
"""

from collections.abc import Mapping

import numpy as np
import polars as pl
from scipy.signal import savgol_filter

KIN_COLS = (
    "vx", "vy", "ax", "ay", "speed", "heading_cos", "heading_sin", "heading_valid",
    "accel_long", "accel_lat",
)  # fmt: skip


def deriv_window_frames(fps: int, window_s: float) -> int:
    """Odd window length in frames nearest to `window_s`, at least 5."""
    n = int(round(float(window_s) * int(fps)))
    n = n + 1 if n % 2 == 0 else n
    return max(n, 5)


def _runs(df: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Add `run`: a new id whenever the group changes, a frame is skipped, or a position is null."""
    ok = pl.col("x").is_not_null() & pl.col("y").is_not_null()
    new = (
        (pl.col("frame").diff().fill_null(0) != 1) | ok.not_() | ok.shift(1).fill_null(False).not_()
    )
    for c in by:
        new = new | (pl.col(c) != pl.col(c).shift(1)).fill_null(True)
    return df.with_columns(new.cum_sum().alias("run"), ok.alias("_ok"))


def kinematics(track: pl.DataFrame, fps: int, cfg: Mapping) -> pl.DataFrame:
    """Per-object derivatives of a positions table.

    `track` has `player_id, period, frame, x, y` (metres, any fixed frame, one row per frame the
    object is on the pitch, nulls allowed). `cfg` is the `surrogate` section. Returns the input
    columns plus `KIN_COLS`, float32 (`heading_valid` bool).
    """
    win = deriv_window_frames(fps, float(cfg["deriv_window_s"]))
    dt = 1.0 / float(fps)
    df = _runs(track.sort("player_id", "period", "frame"), ["player_id", "period"])
    x = df["x"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    y = df["y"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    run = df["run"].to_numpy()
    out = {k: np.full(x.size, np.nan) for k in ("vx", "vy", "ax", "ay")}

    bounds = np.flatnonzero(np.diff(run)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [run.size]])
    for s, e in zip(starts, ends, strict=True):
        if e - s < win or not np.isfinite(x[s]):
            continue
        for src, d1, d2 in ((x, "vx", "ax"), (y, "vy", "ay")):
            seg = src[s:e]
            out[d1][s:e] = savgol_filter(seg, win, 2, deriv=1, delta=dt, mode="interp")
            out[d2][s:e] = savgol_filter(seg, win, 2, deriv=2, delta=dt, mode="interp")

    speed = np.hypot(out["vx"], out["vy"])
    moving = speed >= float(cfg["heading_min_speed_mps"])
    with np.errstate(invalid="ignore", divide="ignore"):
        hc = np.where(moving, out["vx"] / speed, np.nan)
        hs = np.where(moving, out["vy"] / speed, np.nan)
    hold = int(round(float(cfg["heading_hold_s"]) * int(fps)))
    held = (
        pl.DataFrame({"run": run, "hc": hc, "hs": hs})
        .with_columns(pl.col("hc", "hs").fill_nan(None))
        .with_columns(pl.col("hc", "hs").forward_fill(limit=hold).over("run"))
    )
    hc = held["hc"].fill_null(np.nan).to_numpy()
    hs = held["hs"].fill_null(np.nan).to_numpy()
    a_long = out["ax"] * hc + out["ay"] * hs
    a_lat = -out["ax"] * hs + out["ay"] * hc  # positive = accelerating to the left of the heading

    f32 = np.float32
    return df.drop("run", "_ok").with_columns(
        pl.Series("vx", out["vx"].astype(f32)),
        pl.Series("vy", out["vy"].astype(f32)),
        pl.Series("ax", out["ax"].astype(f32)),
        pl.Series("ay", out["ay"].astype(f32)),
        pl.Series("speed", speed.astype(f32)),
        pl.Series("heading_cos", hc.astype(f32)),
        pl.Series("heading_sin", hs.astype(f32)),
        pl.Series("heading_valid", moving),
        pl.Series("accel_long", a_long.astype(f32)),
        pl.Series("accel_lat", a_lat.astype(f32)),
    )
