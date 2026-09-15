"""Coordinate normalisation: the team in possession always attacks toward +x.

Raw tracking and pose come in the provider's fixed pitch frame. `match.json` `home_team_side`
gives the home team's attacking direction per period (`left_to_right` = toward +x). For a sequence
whose attacking team attacks toward -x in its period, negate x and y — a 180° rotation about z,
which keeps the frame right-handed. z is never flipped.

Dynamic events are already normalised by SkillCorner and must NOT go through this rule. If Phase 0
finds that SkillCorner mirrors (negates x only) instead of rotating, `data.event_y_mirror` negates
event y on load so both sources share one frame.
"""

import polars as pl

SIDE_TO_DIR = {"left_to_right": 1, "right_to_left": -1}


def raw_directions(match_meta: dict) -> pl.DataFrame:
    """One row per (period, team_id) with `raw_dir` = +1 if that team attacks toward +x."""
    home = int(match_meta["home_team"]["id"])
    away = int(match_meta["away_team"]["id"])
    rows = []
    for period, side in enumerate(match_meta["home_team_side"], start=1):
        if side not in SIDE_TO_DIR:
            raise ValueError(f"unknown home_team_side value {side!r}")
        d = SIDE_TO_DIR[side]
        rows += [(period, home, d), (period, away, -d)]
    return pl.DataFrame(
        rows, schema={"period": pl.Int8, "team_id": pl.Int32, "raw_dir": pl.Int8}, orient="row"
    )


def raw_directions_from_table(match_meta: pl.DataFrame) -> pl.DataFrame:
    """`raw_directions` from the one-row `match_meta` Parquet table instead of `match.json`."""
    r = match_meta.row(0, named=True)
    return raw_directions(
        {
            "home_team": {"id": r["home_team_id"]},
            "away_team": {"id": r["away_team_id"]},
            "home_team_side": [str(r["home_side_p1"]), str(r["home_side_p2"])],
        }
    )


def attack_sign(directions: pl.DataFrame, period: int, attacking_team_id: int) -> int:
    """+1 if the attacking team attacks toward +x in `period` (no flip needed), else -1."""
    hit = directions.filter((pl.col("period") == period) & (pl.col("team_id") == attacking_team_id))
    if hit.height != 1:
        raise KeyError(f"no direction for period={period}, team={attacking_team_id}")
    return int(hit["raw_dir"][0])


def normalise_direction(
    df: pl.LazyFrame | pl.DataFrame,
    sign: int,
    x_cols: tuple[str, ...] = ("x",),
    y_cols: tuple[str, ...] = ("y",),
) -> pl.LazyFrame | pl.DataFrame:
    """Multiply x and y columns by `sign` (±1). A no-op for sign == +1."""
    if sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, got {sign}")
    if sign == 1:
        return df
    return df.with_columns([(-pl.col(c)).alias(c) for c in (*x_cols, *y_cols)])


def mirror_event_y(df: pl.LazyFrame | pl.DataFrame, y_cols: tuple[str, ...]):
    """Negate event y columns (only when `data.event_y_mirror` is true)."""
    return df.with_columns([(-pl.col(c)).alias(c) for c in y_cols])
