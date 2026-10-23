"""The presser's body (phase 7d): press instants, the forward lane and who closes it.

Pre-registered in `docs/phase7d_analysis_plan.md`. A **press instant** is a kept Phase 7c
engagement (subtypes `engage.press.subtypes`, `other` as an arm) at the event's `frame_start`.
Lanes run from the carrier to every outfield teammate (7b's `carrier` origin, `shadow/cover.py`
unchanged); every outfield defender on a lane is stored, the presser flagged.

The **forward lane** is the lane to the teammate with the largest `forward_m` among those ahead of
the carrier (`forward_m > 0`); an instant with nobody ahead has none. The carrier's next action
(`chosen`) comes from the possession linked by `associated_player_possession_event_id`; never
`high_pass` (O10).
"""

import polars as pl

from bodyshadow.config import Config
from bodyshadow.shadow import cover

EVENT_COLS = ("event_id", "frame_start", "associated_player_possession_event_id")
POSSESSION_COLS = ("event_id", "event_type", "end_type", "player_targeted_id")


def press_instants(
    engagements: pl.DataFrame, events: pl.DataFrame, roster: pl.DataFrame, cfg: Config,
    arm: bool = False,
) -> pl.DataFrame:  # fmt: skip
    """Kept engagements of the press subtypes with frame, teams and the linked possession's pass.

    Columns: `event_id, period, frame, presser_id, carrier_id, attacking_team_id, possession_id,
    subtype, linked, ends_in_pass, target_id`.
    """
    subtypes = [*cfg.engage.press.subtypes, *(cfg.engage.subtype_arm if arm else [])]
    eng = engagements.filter(
        pl.col("drop_reason").is_null() & pl.col("subtype").cast(pl.String).is_in(subtypes)
    ).select(
        "event_id", "period", pl.col("player_id").alias("presser_id"), "carrier_id",
        "possession_id", pl.col("subtype").cast(pl.String),
    )  # fmt: skip
    ev = events.select(EVENT_COLS)
    poss = events.select(POSSESSION_COLS).filter(
        pl.col("event_type").cast(pl.String) == "player_possession"
    )
    ends = (pl.col("end_type").cast(pl.String) == "pass").fill_null(False)
    teams = roster.select(pl.col("player_id").alias("carrier_id"), "team_id")
    return (
        eng.join(ev, on="event_id", how="left")
        .join(
            poss.select(
                pl.col("event_id").alias("associated_player_possession_event_id"),
                pl.lit(True).alias("linked"),
                ends.alias("ends_in_pass"),
                pl.when(ends).then(pl.col("player_targeted_id")).alias("target_id"),
            ),
            on="associated_player_possession_event_id",
            how="left",
        )
        .join(teams, on="carrier_id", how="left")
        .select(
            "event_id",
            "period",
            pl.col("frame_start").cast(pl.Int32).alias("frame"),
            "presser_id",
            "carrier_id",
            pl.col("team_id").cast(pl.Int32).alias("attacking_team_id"),
            "possession_id",
            "subtype",
            pl.col("linked").fill_null(False),
            pl.col("ends_in_pass").fill_null(False),
            pl.col("target_id").cast(pl.Int32),
        )  # fmt: skip
        .sort("frame", "event_id")
    )


def mark_forward_lane(lanes: pl.DataFrame) -> pl.DataFrame:
    """`is_forward_lane`: the max-`forward_m` lane among teammates ahead, per press instant."""
    ahead = pl.col("forward_m") > 0
    best = pl.col("forward_m").filter(ahead).max().over("match_id", "event_id")
    return lanes.with_columns((ahead & (pl.col("forward_m") == best)).fill_null(False).alias(
        "is_forward_lane"
    ))  # fmt: skip


def lane_flags(
    lanes: pl.DataFrame, shadow: pl.DataFrame, width: str | float, cfg: Config
) -> pl.DataFrame:
    """Per lane: closed by the presser / by another defender under `width` (a column or metres).

    With a width column, a defender whose width is null cannot be judged: `presser_judged` is false
    when the presser stands on the lane with a null width, and `closed_by_presser` is then null.
    """
    w = pl.col(width) if isinstance(width, str) else float(width)
    r = float(cfg.shadow.ball_radius_m)
    sh = shadow.with_columns(cover.closed(pl.col("perp_dist_m"), w, r).alias("c"))
    keys = ["match_id", "event_id", "receiver_id"]
    agg = sh.group_by(keys).agg(
        (pl.col("c") & pl.col("is_presser")).any().alias("_p"),
        (pl.col("is_presser") & pl.col("c").is_null()).any().alias("_p_null"),
        (pl.col("c") & ~pl.col("is_presser")).any().alias("_o"),
    )
    out = lanes.join(agg, on=keys, how="left").with_columns(
        pl.col("_p", "_o", "_p_null").fill_null(False)
    )
    return out.with_columns(
        pl.when(pl.col("_p_null")).then(None).otherwise(pl.col("_p")).alias("closed_by_presser"),
        pl.col("_o").alias("closed_by_other"),
        (~pl.col("_p_null")).alias("presser_judged"),
    ).drop("_p", "_o", "_p_null")


def instant_flags(flags: pl.DataFrame) -> pl.DataFrame:
    """Per press instant: has a forward lane, and who closes it (from `lane_flags` output)."""
    fwd = (
        flags.filter(pl.col("is_forward_lane"))
        .select(
            "match_id",
            "event_id",
            pl.col("closed_by_presser").alias("fwd_closed_presser"),
            pl.col("closed_by_other").alias("fwd_closed_other"),
            pl.col("presser_judged").alias("fwd_presser_judged"),
        )
        .unique(["match_id", "event_id"], keep="first")
    )  # equal forward_m: one row
    base = flags.select("match_id", "event_id").unique()
    return base.join(fwd, on=["match_id", "event_id"], how="left").with_columns(
        pl.col("fwd_presser_judged").is_not_null().alias("has_forward_lane")
    )
