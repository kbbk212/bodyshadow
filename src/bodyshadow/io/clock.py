"""Frame clocks. The canonical key is the 10 fps tracking `frame`; pose has its own 25 fps
`pose_frame`, with `pose_frame = 2.5 * frame`. The two align exactly on even tracking frames
(`pose_frame % 5 == 0`), which is where everything decimated to 5 Hz lives.

Time is seconds since the start of the period, from `match_periods[*].start_frame` — never from the
tracking `timestamp` string, which is null before kick-off.
"""

import polars as pl

POSE_PER_TRACKING = 2.5


def pose_to_frame(pose_frame: pl.Expr) -> pl.Expr:
    """Tracking frame for pose frames on the aligned grid (`pose_frame % 5 == 0`), else null."""
    return (
        pl.when(pose_frame % 5 == 0)
        .then((pose_frame // 5 * 2).cast(pl.Int32))
        .otherwise(pl.lit(None, dtype=pl.Int32))
    )


def frame_to_pose(frame: pl.Expr) -> pl.Expr:
    """Pose frame at or just before a tracking frame (exact for even frames)."""
    return (frame * 5 // 2).cast(pl.Int32)


def periods_frame(match_periods: list[dict]) -> pl.DataFrame:
    """`match.json` `match_periods` → one row per period with its start frame."""
    return pl.DataFrame(
        {
            "period": [int(p["period"]) for p in match_periods],
            "start_frame": [int(p["start_frame"]) for p in match_periods],
            "end_frame": [int(p["end_frame"]) for p in match_periods],
        },
        schema={"period": pl.Int8, "start_frame": pl.Int32, "end_frame": pl.Int32},
    )


def t_s(frame: pl.Expr, start_frame: pl.Expr, fps: float) -> pl.Expr:
    """Seconds since the period start (float32). Join `periods_frame` on `period` first."""
    return ((frame - start_frame) / fps).cast(pl.Float32)
