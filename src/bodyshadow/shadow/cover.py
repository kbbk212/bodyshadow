"""The defender shadow: passing lanes a defender closes at every opponent possession (phase 7b).

Phase 4 could only see passes that were *played*. A defender who closes a lane prevents the pass,
so that lane never reaches the sample. Here every opponent possession gives one **instant** (the
`player_possession` event's `frame_start`), and at each instant there is a **lane** from the ball
to every outfield teammate of the carrier — never the provider's `passing_option` list, which is
selected against shadowed lanes (`docs/phase7b_analysis_plan.md` §2).

A defender is **on** a lane when `0 < along < 1` and its perpendicular distance `d` is below
`shadow.near_lane_m`, and **closes** it under a blocking width `w` iff `d < w/2 +
shadow.ball_radius_m`. The variants (dot, habit, measured, canonical) differ only in `w`; positions
and the rule are shared, so a wider variant always closes a superset of lanes.

Only event fields that are not outcome-conditioned are read (`00_data_source.md` O10):
`EVENT_COLS` is the whole list, and `player_targeted_id` / `end_type` serve the H3 choice sets only.
"""

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.geometry.capsules import capsules_from_keypoints, derive_keypoints
from bodyshadow.geometry.width import projected_width
from bodyshadow.shadow.passes import is_restart
from bodyshadow.value.canonical import canonical_keypoints

INSTANTS = ("possession_start", "pass_moment", "every_5hz")
ORIGINS = ("ball", "carrier")
EVENT_COLS = (
    "match_id", "event_id", "event_type", "period", "frame_start", "frame_end", "player_id",
    "team_id", "phase_index", "end_type", "start_type", "game_interruption_before",
    "fully_extrapolated", "player_targeted_id",
)  # fmt: skip
OUTCOME_CONDITIONED = ("high_pass", "pass_outcome", "xpass_completion", "xthreat")
FIVE_HZ_STEP = 2  # 5 Hz on the 10 fps clock
EPS_LEN_M = 1e-3


# --------------------------------------------------------------------------- instants


def candidate_instants(
    events: pl.DataFrame, cfg: Config, instant: str | None = None
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Every opponent possession that survives the event filters, at its instant frame(s).

    Returns `(rows, counts)`; rows carry `event_id, period, frame, carrier_id, attacking_team_id,
    phase_index, ends_in_pass, target_id`. Restarts and `fully_extrapolated` follow the Phase 4a
    rules (`passblock.drop_restarts`, `passblock.drop_fully_extrapolated`), reused, not redefined.
    """
    instant = str(cfg.shadow.instant) if instant is None else instant
    if instant not in INSTANTS:
        raise ValueError(f"shadow.instant must be one of {INSTANTS}, got {instant!r}")
    pb = cfg.passblock
    counts: dict[str, int] = {}
    df = events.select(EVENT_COLS).filter(
        (pl.col("event_type").cast(pl.String) == "player_possession")
        & pl.col("player_id").is_not_null()
        & pl.col("team_id").is_not_null()
    )
    counts["possessions"] = df.height
    if bool(pb.drop_restarts):
        df = df.filter(~is_restart())
        counts["not_restart"] = df.height
    if bool(pb.drop_fully_extrapolated):
        df = df.filter(~pl.col("fully_extrapolated").fill_null(False))
        counts["not_fully_extrapolated"] = df.height

    ends_in_pass = (pl.col("end_type").cast(pl.String) == "pass").fill_null(False)
    df = df.with_columns(
        ends_in_pass.alias("ends_in_pass"),
        pl.when(ends_in_pass).then(pl.col("player_targeted_id")).alias("target_id"),
    )
    if instant == "possession_start":
        df = df.with_columns(pl.col("frame_start").alias("frame"))
    elif instant == "pass_moment":
        df = df.filter(pl.col("ends_in_pass")).with_columns(pl.col("frame_end").alias("frame"))
    else:  # every 5 Hz frame inside the possession
        first = (pl.col("frame_start") + FIVE_HZ_STEP - 1) // FIVE_HZ_STEP * FIVE_HZ_STEP
        df = df.with_columns(
            pl.int_ranges(first, pl.col("frame_end") + 1, FIVE_HZ_STEP, dtype=pl.Int32).alias(
                "frame"
            )
        ).explode("frame", empty_as_null=True)
        df = df.filter(pl.col("frame").is_not_null())
    counts["instants"] = df.height
    out = df.select(
        "match_id",
        "event_id",
        pl.col("period").cast(pl.Int8),
        pl.col("frame").cast(pl.Int32),
        pl.col("player_id").cast(pl.Int32).alias("carrier_id"),
        pl.col("team_id").cast(pl.Int32).alias("attacking_team_id"),
        "phase_index",
        "ends_in_pass",
        pl.col("target_id").cast(pl.Int32),
    ).sort("frame", "event_id")
    return out, counts


def possession_instants(
    events: pl.DataFrame,
    positions: pl.DataFrame,
    players: pl.DataFrame,
    cfg: Config,
    instant: str | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """The kept instants, numbered `instant_id` in frame order, and the funnel counts.

    `positions` holds `frame, player_id, x_m, y_m, detected` (any orientation): an instant is kept
    only when its carrier has a position at that frame and, if `shadow.require_detected.carrier`,
    is detected there. `players` (`player_id, team_id, is_gk`) is accepted so the funnel can be
    extended without changing callers; the carrier's team comes from the event.
    """
    del players
    rows, counts = candidate_instants(events, cfg, instant)
    carrier = positions.select(
        "frame",
        pl.col("player_id").alias("carrier_id"),
        (pl.col("x_m").is_not_null() & pl.col("y_m").is_not_null()).alias("_present"),
        pl.col("detected").fill_null(False).alias("_detected"),
    )
    rows = rows.join(carrier, on=["frame", "carrier_id"], how="left")
    rows = rows.filter(pl.col("_present").fill_null(False))
    counts["carrier_in_tracking"] = rows.height
    if bool(cfg.shadow.require_detected.carrier):
        rows = rows.filter(pl.col("_detected"))
        counts["carrier_detected"] = rows.height
    rows = rows.drop("_present", "_detected").with_columns(
        pl.int_range(pl.len(), dtype=pl.Int32).alias("instant_id")
    )
    return rows, counts


# --------------------------------------------------------------------------- lanes


def lane_geometry(
    origin: np.ndarray, receivers: np.ndarray, defenders: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(length (R,), along (R, D), perp (R, D))` for every lane origin -> receiver and defender.

    The same quantities as `lane.lane_features` (perpendicular distance on the segment, endpoint
    distance off it), vectorised over lanes: an instant has ten lanes and ten defenders, and a
    match has thousands of instants.
    """
    origin = np.asarray(origin, np.float32).reshape(2)
    rcv = np.asarray(receivers, np.float32).reshape(-1, 2)
    dfd = np.asarray(defenders, np.float32).reshape(-1, 2)
    v = rcv - origin
    length = np.linalg.norm(v, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = v / length[:, None]
    n = np.stack([-u[:, 1], u[:, 0]], axis=1)  # z_hat x u
    rel = dfd - origin  # (D, 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        along = (rel @ u.T).T / length[:, None]  # (R, D)
    signed = (rel @ n.T).T
    to_origin = np.linalg.norm(rel, axis=1)[None, :]
    to_rcv = np.linalg.norm(dfd[None, :, :] - rcv[:, None, :], axis=2)
    on = (along >= 0.0) & (along <= 1.0)
    perp = np.where(on, np.abs(signed), np.minimum(to_origin, to_rcv))
    return length.astype(np.float32), along.astype(np.float32), perp.astype(np.float32)


def lane_origin(instant: dict, frame_xy: pl.DataFrame, origin: str) -> tuple[np.ndarray, bool]:
    """The tracked ball if detected (and `origin == "ball"`), else the carrier's position."""
    if origin not in ORIGINS:
        raise ValueError(f"origin must be one of {ORIGINS}, got {origin!r}")
    if origin == "ball" and "ball_x_m" in instant:
        b = np.array([instant["ball_x_m"], instant["ball_y_m"]], dtype=np.float32)
        if bool(instant.get("ball_detected")) and np.isfinite(b).all():
            return b, False
    c = frame_xy.filter(pl.col("player_id") == instant["carrier_id"])
    return np.array([c["x_m"][0], c["y_m"][0]], dtype=np.float32), True


def teammate_lanes(
    instant: dict, frame_xy: pl.DataFrame, cfg: Config, origin: str = "ball"
) -> pl.DataFrame:
    """One row per lane from the origin to an outfield teammate of the carrier.

    `instant`: a row of `possession_instants` plus `ball_x_m, ball_y_m, ball_detected` (normalised).
    `frame_xy`: everyone on the pitch at that frame, **normalised** — `player_id, team_id, is_gk,
    x_m, y_m, detected`. Never the carrier, never a keeper; lengths within
    `[passblock.min_pass_length_m, passblock.max_pass_length_m]`. `receiver_pressure_m` is the
    distance to the nearest outfield opponent (`lane.pressure`'s rule).
    """
    pb = cfg.passblock
    xy = frame_xy.filter(pl.col("x_m").is_not_null() & pl.col("y_m").is_not_null())
    team = int(instant["attacking_team_id"])
    mates = xy.filter(
        (pl.col("team_id") == team)
        & ~pl.col("is_gk")
        & (pl.col("player_id") != instant["carrier_id"])
    )
    opp = xy.filter((pl.col("team_id") != team) & ~pl.col("is_gk"))
    o, from_carrier = lane_origin(instant, xy, origin)
    rcv = mates.select("x_m", "y_m").to_numpy().astype(np.float32)
    length, _, _ = lane_geometry(o, rcv, np.zeros((0, 2), np.float32))
    opp_xy = opp.select("x_m", "y_m").to_numpy().astype(np.float32)
    if opp_xy.size and rcv.size:
        pressure = np.linalg.norm(rcv[:, None, :] - opp_xy[None, :, :], axis=2).min(axis=1)
    else:
        pressure = np.full(rcv.shape[0], np.nan, np.float32)
    target = instant.get("target_id")
    ends = bool(instant["ends_in_pass"])
    ids = mates["player_id"].to_numpy()
    out = pl.DataFrame(
        {
            "receiver_id": pl.Series(ids, dtype=pl.Int32),
            "origin_is_carrier": pl.Series([from_carrier] * ids.size, dtype=pl.Boolean),
            "lane_m": pl.Series(length, dtype=pl.Float32),
            "forward_m": pl.Series((rcv[:, 0] - o[0]) if ids.size else [], dtype=pl.Float32),
            "receiver_pressure_m": pl.Series(pressure, dtype=pl.Float32).fill_nan(None),
            "receiver_detected": mates["detected"].fill_null(False),
            "chosen": pl.Series(
                [(int(i) == target) if ends else None for i in ids], dtype=pl.Boolean
            ),
            "ends_in_pass": pl.Series([ends] * ids.size, dtype=pl.Boolean),
            "attacking_team_id": pl.Series([team] * ids.size, dtype=pl.Int32),
            "rx": pl.Series(rcv[:, 0], dtype=pl.Float32),
            "ry": pl.Series(rcv[:, 1], dtype=pl.Float32),
            "ox": pl.Series([o[0]] * ids.size, dtype=pl.Float32),
            "oy": pl.Series([o[1]] * ids.size, dtype=pl.Float32),
        }
    )
    lo, hi = float(pb.min_pass_length_m), float(pb.max_pass_length_m)
    return out.filter((pl.col("lane_m") >= lo) & (pl.col("lane_m") <= hi))


def lane_defenders(lanes: pl.DataFrame, frame_xy: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Every outfield defender on a lane: `receiver_id, player_id, along, perp_dist_m,
    defender_detected, ux, uy` (`ux, uy` the lane direction, for the body widths).

    `lanes` is `teammate_lanes` output (its `rx, ry, ox, oy` columns). Only `0 < along < 1` and
    `perp_dist_m < shadow.near_lane_m` are returned: a defender farther away closes the lane under
    no variant, so storing it would only grow the table.
    """
    empty = pl.DataFrame(
        schema={"receiver_id": pl.Int32, "player_id": pl.Int32, "along": pl.Float32,
                "perp_dist_m": pl.Float32, "defender_detected": pl.Boolean, "ux": pl.Float32,
                "uy": pl.Float32},
    )  # fmt: skip
    if lanes.height == 0:
        return empty
    team = int(lanes["attacking_team_id"][0])
    dfd = frame_xy.filter(
        pl.col("x_m").is_not_null()
        & pl.col("y_m").is_not_null()
        & ~pl.col("is_gk")
        & (pl.col("team_id") != team)
    )
    if dfd.height == 0:
        return empty
    o = np.array([lanes["ox"][0], lanes["oy"][0]], dtype=np.float32)
    rcv = lanes.select("rx", "ry").to_numpy().astype(np.float32)
    dxy = dfd.select("x_m", "y_m").to_numpy().astype(np.float32)
    length, along, perp = lane_geometry(o, rcv, dxy)
    near = (along > 0.0) & (along < 1.0) & (perp < float(cfg.shadow.near_lane_m))
    li, di = np.nonzero(near)
    u = (rcv[li] - o) / length[li, None]
    return pl.DataFrame(
        {
            "receiver_id": pl.Series(lanes["receiver_id"].to_numpy()[li], dtype=pl.Int32),
            "player_id": pl.Series(dfd["player_id"].to_numpy()[di], dtype=pl.Int32),
            "along": pl.Series(along[li, di], dtype=pl.Float32),
            "perp_dist_m": pl.Series(perp[li, di], dtype=pl.Float32),
            "defender_detected": pl.Series(dfd["detected"].fill_null(False).to_numpy()[di]),
            "ux": pl.Series(u[:, 0], dtype=pl.Float32),
            "uy": pl.Series(u[:, 1], dtype=pl.Float32),
        }
    )


def exposure_rows(instant: dict, frame_xy: pl.DataFrame, origin_xy: np.ndarray) -> pl.DataFrame:
    """Every outfield defender on the pitch at the instant: the denominator of every rate."""
    d = frame_xy.filter((pl.col("team_id") != instant["attacking_team_id"]) & ~pl.col("is_gk"))
    present = d["x_m"].is_not_null() & d["y_m"].is_not_null()
    dist = np.hypot(
        d["x_m"].to_numpy().astype(np.float32) - origin_xy[0],
        d["y_m"].to_numpy().astype(np.float32) - origin_xy[1],
    )
    return pl.DataFrame(
        {
            "player_id": d["player_id"].cast(pl.Int32),
            "team_id": d["team_id"].cast(pl.Int32),
            "present": present,
            "detected": d["detected"].fill_null(False) & present,
            "dist_ball_m": pl.Series(dist, dtype=pl.Float32).fill_nan(None),
        }
    )


def closed(perp_dist_m: pl.Expr, width_m: pl.Expr | float, ball_radius_m: float) -> pl.Expr:
    """True iff the defender closes the lane under width `w`: `d < w/2 + r_ball`.

    Null when the width is null (an unusable body is not a dot): sums skip it, and the caller
    reports how many rows each variant could judge.
    """
    w = width_m if isinstance(width_m, pl.Expr) else pl.lit(float(width_m))
    return perp_dist_m < (w / 2.0 + float(ball_radius_m))


# --------------------------------------------------------------------------- bodies


def _band(cfg: Config) -> tuple[float, float]:
    b = cfg.passblock.ground_band_m
    return float(b[0]), float(b[1])


def lane_widths(
    kp: np.ndarray,
    names: tuple[str, ...],
    owner: np.ndarray,
    directions: np.ndarray,
    cfg: Config,
    scale: np.ndarray | None = None,
    usable: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """`(ground_band (N,), full_height (N,))` width of body `owner[i]` across lane `directions[i]`.

    `kp (D, K, 3)` normalised keypoints, `directions (N, 2)` unit lane directions. The ground band
    is `passblock.ground_band_m` — the band behind Phase 4's "+35 cm". NaN where the body is
    unusable (`capsules.usable_mask`, and `usable` when given: the Phase 2 rule), never the dot.
    """
    owner = np.asarray(owner, dtype=np.int64)
    n = owner.size
    band_w = np.full(n, np.nan, np.float32)
    full_w = np.full(n, np.nan, np.float32)
    if n == 0 or kp.shape[0] == 0:
        return band_w, full_w
    caps, _ = capsules_from_keypoints(kp, names, cfg, scale=scale)
    ok = caps.usable.copy()
    if usable is not None:
        ok &= np.asarray(usable, dtype=bool)
    band = _band(cfg)
    for i in range(n):
        if not ok[owner[i]]:
            continue
        d3 = np.array([directions[i, 0], directions[i, 1], 0.0], dtype=np.float32)
        band_w[i] = projected_width(caps, d3, z_band=band).union_m[owner[i]]
        full_w[i] = projected_width(caps, d3).union_m[owner[i]]
    return band_w, full_w


def canonical_lane_widths(
    kp: np.ndarray,
    names: tuple[str, ...],
    owner: np.ndarray,
    directions: np.ndarray,
    ball_xy: np.ndarray,
    cfg: Config,
    usable: np.ndarray | None = None,
) -> np.ndarray:
    """Ground-band width of the 5a canonical body at the measured pelvis, facing the ball.

    The stance is `anthropometry.canonical_stance`, unchanged: fixed height, radius scale 1, as the
    Phase 5 counterfactual. Null where the measured body is unusable — its pelvis is where the
    canonical body stands, so without it there is nothing to place.
    """
    stance = cfg.anthropometry.canonical_stance
    if str(stance.facing) != "ball":
        raise ValueError("the lane shadow places the canonical body facing the ball only")
    owner = np.asarray(owner, dtype=np.int64)
    out = np.full(owner.size, np.nan, np.float32)
    if owner.size == 0 or kp.shape[0] == 0:
        return out
    full, full_names = derive_keypoints(kp, names)
    pelvis = full[:, full_names.index("midHip"), :2]
    caps_meas, _ = capsules_from_keypoints(kp, names, cfg)
    ok = caps_meas.usable & np.isfinite(pelvis).all(axis=1)
    if usable is not None:
        ok &= np.asarray(usable, dtype=bool)
    if not ok.any():
        return out
    v = np.asarray(ball_xy, np.float32).reshape(1, 2) - pelvis
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        face = np.where(norm > EPS_LEN_M, v / norm, np.array([[1.0, 0.0]], np.float32))
    face = np.where(np.isfinite(face), face, np.array([[1.0, 0.0]], np.float32))
    xy = np.where(np.isfinite(pelvis), pelvis, 0.0)
    kept = tuple(n for n in names if n not in set(cfg.stream.drop_keypoints))  # Phase 5's layout
    canon = canonical_keypoints(xy, face, kept, stance)
    caps, _ = capsules_from_keypoints(canon, kept, cfg)
    band = _band(cfg)
    for i in range(owner.size):
        if not ok[owner[i]]:
            continue
        d3 = np.array([directions[i, 0], directions[i, 1], 0.0], dtype=np.float32)
        out[i] = projected_width(caps, d3, z_band=band).union_m[owner[i]]
    return out


# --------------------------------------------------------------------------- habit width


def habit_calibration(pose_rows: pl.DataFrame) -> dict[str, float]:
    """`c` = mean measured lane width / mean `projected_width_m` over the same defender-instants.

    `pose_rows`: `match_id, width_measured_m, projected_width_m`. One `c` per pose match; each is
    checked on the *other* match as the relative error of the widths it predicts there
    (`check_<fitted>_on_<other>`); `pooled` is fitted on every row and is the one used.
    """
    rows = pose_rows.drop_nulls(["width_measured_m", "projected_width_m"]).filter(
        pl.col("projected_width_m") > 0
    )
    if rows.height == 0:
        raise ValueError("no pose rows with both a lane width and a projected width")
    per = rows.group_by("match_id").agg(
        pl.col("width_measured_m").sum().alias("lane"),
        pl.col("projected_width_m").sum().alias("proj"),
        pl.len().alias("n"),
    )
    out: dict[str, float] = {}
    sums = {int(r["match_id"]): r for r in per.iter_rows(named=True)}
    for mid, r in sums.items():
        out[f"c_{mid}"] = float(r["lane"] / r["proj"])
        out[f"n_{mid}"] = float(r["n"])
    for fit in sums:
        for other in sums:
            if fit != other:
                predicted = out[f"c_{fit}"] * sums[other]["proj"]
                out[f"check_{fit}_on_{other}"] = float(predicted / sums[other]["lane"] - 1.0)
    out["pooled"] = float(rows["width_measured_m"].sum() / rows["projected_width_m"].sum())
    out["n"] = float(rows.height)
    return out


def habit_widths(habits: pl.DataFrame, c: float) -> pl.DataFrame:
    """Per `(match_id, player_id)`: `width_habit_m = mean width_hat x c` (the league width)."""
    return habits.select(
        "match_id",
        "player_id",
        (pl.col("width_hat_mean") * float(c)).cast(pl.Float32).alias("width_habit_m"),
    )


# --------------------------------------------------------------------------- per defender


def per_player_match(
    shadow: pl.LazyFrame | pl.DataFrame,
    exposure: pl.LazyFrame | pl.DataFrame,
    widths: dict[str, pl.Expr | float],
    cfg: Config,
    require_detected: bool | None = None,
) -> pl.DataFrame:
    """Per `(match_id, player_id)`: `possessions_faced`, and per variant `v` in `widths`:
    `lanes_closed_v`, `judged_v` (lane-defender rows with a width) and `rate_v`.

    Exposure counts instants where the defender is present and, if
    `shadow.require_detected.defender`, detected; lane credit follows the same rule, so a defender
    is never credited at an instant they do not count in. `require_detected` overrides the config
    for the detection arm. `qualifies` marks
    `possessions_faced >= shadow.min_possessions_per_match`.
    """
    sh = cfg.shadow
    need_det = bool(sh.require_detected.defender) if require_detected is None else require_detected
    exp = exposure.lazy().filter(pl.col("present"))
    if need_det:
        exp = exp.filter(pl.col("detected"))
    faced = exp.group_by("match_id", "player_id").agg(
        pl.col("team_id").first(), pl.len().cast(pl.Int32).alias("possessions_faced")
    )
    s = shadow.lazy()
    if need_det:
        s = s.filter(pl.col("defender_detected"))
    r = float(sh.ball_radius_m)
    aggs = []
    for name, w in widths.items():
        width = w if isinstance(w, pl.Expr) else pl.lit(float(w))
        flag = closed(pl.col("perp_dist_m"), width, r).cast(pl.Int32)
        aggs += [
            flag.sum().alias(f"lanes_closed_{name}"),
            width.is_not_null().cast(pl.Int32).sum().alias(f"judged_{name}"),
        ]
    closed_sums = s.group_by("match_id", "player_id").agg(aggs)
    out = (
        faced.join(closed_sums, on=["match_id", "player_id"], how="left")
        .with_columns(
            pl.col(
                [f"lanes_closed_{n}" for n in widths] + [f"judged_{n}" for n in widths]
            ).fill_null(0)
        )
        .with_columns(
            *[
                (pl.col(f"lanes_closed_{n}") / pl.col("possessions_faced"))
                .cast(pl.Float32)
                .alias(f"rate_{n}")
                for n in widths
            ],
            (pl.col("possessions_faced") >= int(sh.min_possessions_per_match)).alias("qualifies"),
        )
        .sort("match_id", "player_id")
    )
    return out.collect()
