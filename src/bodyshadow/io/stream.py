"""Streaming loader: iterate a match one sequence at a time, never materialising a match (phase 1).

Predicates, each on a `LazyFrame` before any collect, cheapest first:

1. **Subsample** — `pose_frame % (pose_fps // hz) == 0` on pose tables, `frame % (tracking_fps //
   hz) == 0` on tracking tables; both select the same instants. Pushed into the Parquet scan.
2. **Keypoint subset** — `kp not in stream.drop_keypoints`. Pushed into the scan.
3. **Defensive phase** — the sequence's owned frame window (`sequences.owned_windows`, the same
   ownership `frame_labels` uses) and the players of its `defending_team_id` (`players.team_id`;
   tracking rows carry no team).
4. **Radius** — player-frames within `stream.defender_radius_m` of the ball, computed on the
   positions table (~23 rows per instant), then semi-joined into pose (~23 joints per player).

Positions (players + ball) come from the pose file for pose matches when
`data.geometry_source == pose_file`, else from the tracking file. The pose file lists the whole
squad on every frame, players not on the pitch at made-up in-pitch positions (`00_data_source.md`
O11); `keep_on_pitch` drops them before anything else sees the positions.

`iter_by_sequence` converts cm → m, flips the attack direction for the sequence's attacking team
(02 §5.4) and pivots pose to dense float32 arrays — here and nowhere else.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.io import coords
from bodyshadow.io.convert import scan
from bodyshadow.io.joints import JOINTS, KP_ID
from bodyshadow.io.phases import uses_pose_geometry
from bodyshadow.io.schemas import BALL_ID
from bodyshadow.io.sequences import owned_windows
from bodyshadow.runtime.memory import assert_available_ram

TABLES = ("pose", "tracking", "pose_clean")
POSE_TABLES = ("pose", "pose_clean")
POSE_CLEAN_HZ = 5  # phase 2 decimates to 5 Hz, keyed by the tracking frame
CM_PER_M = 100.0
MM_PER_M = 1000.0


@dataclass(frozen=True)
class SequenceFrame:
    match_id: int
    sequence_id: int
    period: int
    attacking_team_id: int
    defending_team_id: int
    possession_id: int
    attack_sign: int  # +1 / -1: raw x, y were multiplied by this to normalise
    frames: np.ndarray  # (F,) int32, 10 fps clock
    pose_frames: np.ndarray  # (F,) int32, 25 fps clock (floor for odd tracking frames)
    player_ids: np.ndarray  # (P,) int32 — defenders inside the radius at ANY instant
    in_radius: np.ndarray  # (F, P) bool — defender inside the radius at this instant
    pose: np.ndarray  # (F, P, K, 3) float32 metres, normalised, NaN = missing
    err: np.ndarray  # (F, P, K) float32 metres — provider p90_mae
    kp_names: tuple[str, ...]  # length K
    tracking: pl.DataFrame  # all players + ball (player_id = BALL_ID) at these instants, normalised
    ball: np.ndarray  # (F, 3) float32 metres, normalised
    ball_detected: np.ndarray  # (F,) bool
    usable: np.ndarray | None = None  # (F, P) bool, `pose_clean` only: the phase 2 usability rule


def _step(fps: int, hz: int, what: str) -> int:
    if hz <= 0 or fps % hz:
        raise ValueError(f"subsample_hz={hz} does not divide the {what} rate ({fps} fps)")
    return fps // hz


def kept_kp_ids(cfg: Config) -> np.ndarray:
    dropped = {KP_ID[name] for name in cfg.stream.drop_keypoints}
    return np.array([i for i in range(len(JOINTS)) if i not in dropped], dtype=np.int8)


def pose_lazy(cfg: Config, match_id: int, subsample_hz: int | None = None) -> pl.LazyFrame:
    """The `pose` table with predicates 1–2 (subsample, keypoint subset) pushed into the scan."""
    hz = subsample_hz or int(cfg.stream.subsample_hz)
    step = _step(int(cfg.data.pose_fps), hz, "pose")
    lf = scan(cfg.paths.parquet_root, "pose", [match_id])
    if step > 1:
        lf = lf.filter(pl.col("pose_frame") % step == 0)
    dropped = sorted(KP_ID[name] for name in cfg.stream.drop_keypoints)
    if dropped:
        lf = lf.filter(~pl.col("kp").is_in(dropped))
    return lf


def on_pitch(cfg: Config, match_id: int) -> pl.DataFrame:
    """`player_id, first_frame, last_frame` (10 fps clock): when each player is on the pitch.

    The tracking file lists only the 22 players on the pitch; the pose file lists the whole squad
    every frame, substitutes on the bench and players already replaced included, at made-up
    positions inside the pitch (O11). `players.start_s` cannot do it: it runs on a match clock while
    the frame clock restarts each half, and first-half stoppage time makes the conversion ambiguous.
    """
    return on_pitch_lazy(cfg, match_id).collect()


def on_pitch_lazy(cfg: Config, match_id: int) -> pl.LazyFrame:
    return (
        scan(cfg.paths.parquet_root, "tracking", [match_id])
        .filter(pl.col("x_cm").is_not_null())
        .group_by("player_id")
        .agg(pl.col("frame").min().alias("first_frame"), pl.col("frame").max().alias("last_frame"))
    )


def keep_on_pitch(lf: pl.LazyFrame, cfg: Config, match_id: int) -> pl.LazyFrame:
    """Drop `pose_tracking` rows of players not on the pitch at that frame; the ball is kept.

    `lf` needs `pose_frame` and `player_id`; a player the tracking file never lists is dropped.
    """
    frame = pl.col("pose_frame") * 2 // 5
    return (
        lf.join(on_pitch_lazy(cfg, match_id), on="player_id", how="left")
        .filter(
            (pl.col("player_id") == BALL_ID)
            | frame.is_between(pl.col("first_frame"), pl.col("last_frame"))
        )
        .drop("first_frame", "last_frame")
    )


def positions_lazy(
    cfg: Config, match_id: int, subsample_hz: int | None = None
) -> tuple[pl.LazyFrame, str]:
    """Players and ball at the subsampled instants, raw orientation, plus the native clock column.

    Columns: `period, frame, pose_frame, player_id, x_cm, y_cm, z_cm (ball only), is_detected`.
    """
    hz = subsample_hz or int(cfg.stream.subsample_hz)
    pq = cfg.paths.parquet_root
    if uses_pose_geometry(cfg, match_id):
        step = _step(int(cfg.data.pose_fps), hz, "pose")
        lf = scan(pq, "pose_tracking", [match_id])
        if step > 1:
            lf = lf.filter(pl.col("pose_frame") % step == 0)
        lf = keep_on_pitch(lf, cfg, match_id).select(
            "period", (pl.col("pose_frame") * 2 // 5).cast(pl.Int32).alias("frame"), "pose_frame",
            "player_id", "x_cm", "y_cm", "z_cm", "is_detected",
        )  # fmt: skip
        return lf, "pose_frame"
    step = _step(int(cfg.data.tracking_fps), hz, "tracking")
    players = scan(pq, "tracking", [match_id]).select(
        "period", "frame", "player_id", "x_cm", "y_cm",
        pl.lit(None, dtype=pl.Int16).alias("z_cm"), "is_detected",
    )  # fmt: skip
    ball = scan(pq, "ball", [match_id]).select(
        "period", "frame", pl.lit(BALL_ID, dtype=pl.Int32).alias("player_id"),
        "x_cm", "y_cm", "z_cm", "is_detected",
    )  # fmt: skip
    lf = pl.concat([players, ball], how="vertical")
    if step > 1:
        lf = lf.filter(pl.col("frame") % step == 0)
    lf = lf.select(
        "period", "frame", (pl.col("frame") * 5 // 2).cast(pl.Int32).alias("pose_frame"),
        "player_id", "x_cm", "y_cm", "z_cm", "is_detected",
    )  # fmt: skip
    return lf, "frame"


def _index(sorted_keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions of `values` in `sorted_keys` and a mask of the values present."""
    idx = np.searchsorted(sorted_keys, values)
    ok = idx < sorted_keys.size
    ok[ok] = sorted_keys[idx[ok]] == values[ok]
    return idx, ok


def iter_by_sequence(
    cfg: Config,
    match_id: int,
    skip: Callable[[int, int], bool] | None = None,
    subsample_hz: int | None = None,
    table: str = "pose",
) -> Iterator[SequenceFrame]:
    """Yield one `SequenceFrame` per sequence of the match (needs `scripts.build_sequences`).

    `skip(match_id, sequence_id)` is checked before any I/O for that sequence. `table="tracking"`
    streams 2D-only (pose/err have K = 0). `table="pose_clean"` streams the phase 2 output — 5 Hz,
    already normalised and ground-anchored, so it is not flipped again — and fills `usable` with
    that phase's own per-defender-frame rule from `pose_coverage`; the radius and phase predicates
    were already applied when it was written.
    """
    if table not in TABLES:
        raise ValueError(f"table must be one of {TABLES}, got {table!r}")
    if table in POSE_TABLES and match_id not in cfg.data.pose_match_ids:
        raise ValueError(f"match {match_id} has no pose (data.pose_match_ids)")
    hz = subsample_hz or int(cfg.stream.subsample_hz)
    if table == "pose_clean" and hz != POSE_CLEAN_HZ:
        raise ValueError(f"pose_clean exists only at {POSE_CLEAN_HZ} Hz, asked for {hz} Hz")
    pq = cfg.paths.parquet_root

    seqs = owned_windows(scan(cfg.paths.derived_root, "sequences", [match_id]).collect())
    meta = scan(pq, "match_meta", [match_id]).collect()
    team_of = scan(pq, "players", [match_id]).select("player_id", "team_id").collect()
    dirs = coords.raw_directions_from_table(meta)
    positions, native = positions_lazy(cfg, match_id, hz)

    if table in POSE_TABLES:
        key = "pose_frame"
        step = _step(int(cfg.data.pose_fps), hz, "pose")
        if native == "frame" and step % 5:
            raise ValueError(
                f"subsample_hz={hz}: tracking-file geometry only aligns with pose at even frames"
            )
        pose = pose_lazy(cfg, match_id, hz)
        kp_keep = kept_kp_ids(cfg)
        kp_lookup = np.full(len(JOINTS), -1, dtype=np.int64)
        kp_lookup[kp_keep] = np.arange(kp_keep.size)
        kp_names = tuple(JOINTS[i] for i in kp_keep)
    else:
        key = "frame"
        step = _step(int(cfg.data.tracking_fps), hz, "tracking")
        kp_names = ()
    radius_cm = int(round(float(cfg.stream.defender_radius_m) * CM_PER_M))
    ball_fallback_z = np.float32(cfg.geometry.ball_height_fallback_m)

    for row in seqs.iter_rows(named=True):
        sid = int(row["sequence_id"])
        if skip is not None and skip(match_id, sid):
            continue
        s, e = int(row["own_start"]), int(row["own_end"])
        pf_lo, pf_hi = (
            (5 * s + 1) // 2,
            (5 * (e + 1) - 1) // 2,
        )  # pose frames whose floor frame is in [s, e]
        lo, hi = (pf_lo, pf_hi) if key == "pose_frame" else (s, e)
        instants = np.arange(-(-lo // step) * step, hi + 1, step, dtype=np.int32)
        if instants.size == 0:
            continue
        assert_available_ram(cfg.runtime.min_free_ram_gb, f"match {match_id} seq {sid}")
        sign = coords.attack_sign(dirs, int(row["period"]), int(row["attacking_team_id"]))

        window = (
            pl.col("pose_frame").is_between(pf_lo, pf_hi)
            if native == "pose_frame"
            else pl.col("frame").is_between(s, e)
        )
        pos = positions.filter(window).collect().join(team_of, on="player_id", how="left")
        ball = pos.filter(pl.col("player_id") == BALL_ID)
        dx = pl.col("x_cm").cast(pl.Int64) - pl.col("bx")
        dy = pl.col("y_cm").cast(pl.Int64) - pl.col("by")
        near = (
            pos.filter(pl.col("team_id") == row["defending_team_id"])
            .join(
                ball.select(
                    key,
                    pl.col("x_cm").cast(pl.Int64).alias("bx"),
                    pl.col("y_cm").cast(pl.Int64).alias("by"),
                ),
                on=key,
            )  # fmt: skip
            .filter((dx * dx + dy * dy) <= radius_cm * radius_cm)
            .select(key, "player_id")
        )
        player_ids = np.unique(near["player_id"].to_numpy()).astype(np.int32)
        F, P = instants.size, player_ids.size
        in_radius = np.zeros((F, P), dtype=bool)
        if P:
            nfi, nok = _index(instants, near[key].to_numpy())
            npi = np.searchsorted(player_ids, near["player_id"].to_numpy())
            in_radius[nfi[nok], npi[nok]] = True

        frames = instants * 2 // 5 if key == "pose_frame" else instants
        pose_frames = instants if key == "pose_frame" else instants * 5 // 2
        usable = None

        if table == "pose_clean":
            K = kp_keep.size
            pose_arr = np.full((F, P, K, 3), np.nan, dtype=np.float32)
            err = np.full((F, P, K), np.nan, dtype=np.float32)
            usable = np.zeros((F, P), dtype=bool)
            if P:
                derived = cfg.paths.derived_root
                frame_list, id_list = frames.tolist(), player_ids.tolist()
                rows = (
                    scan(derived, "pose_clean", [match_id])
                    .filter(pl.col("frame").is_in(frame_list) & pl.col("player_id").is_in(id_list))
                    .select("frame", "player_id", "kp", "x_cm", "y_cm", "z_cm", "p90_err_mm")
                    .collect()
                )
                fi, ok = _index(frames.astype(np.int32), rows["frame"].to_numpy())
                pi = np.searchsorted(player_ids, rows["player_id"].to_numpy())
                ki = kp_lookup[rows["kp"].to_numpy()]
                fi, pi, ki = fi[ok], pi[ok], ki[ok]
                xyz = np.stack(
                    [rows[c].to_numpy()[ok] for c in ("x_cm", "y_cm", "z_cm")], axis=1
                ).astype(np.float32) / np.float32(CM_PER_M)
                pose_arr[fi, pi, ki] = xyz  # already normalised and ground-anchored by phase 2
                p90 = rows["p90_err_mm"].cast(pl.Float32).fill_null(np.nan).to_numpy()[ok]
                err[fi, pi, ki] = p90 / np.float32(MM_PER_M)
                cov = (
                    scan(derived, "pose_coverage", [match_id])
                    .filter(pl.col("frame").is_in(frame_list) & pl.col("player_id").is_in(id_list))
                    .select("frame", "player_id", "usable")
                    .collect()
                )
                ci, cok = _index(frames.astype(np.int32), cov["frame"].to_numpy())
                cp = np.searchsorted(player_ids, cov["player_id"].to_numpy())
                usable[ci[cok], cp[cok]] = cov["usable"].to_numpy()[cok]
        elif table == "pose":
            K = kp_keep.size
            pose_arr = np.full((F, P, K, 3), np.nan, dtype=np.float32)
            err = np.full((F, P, K), np.nan, dtype=np.float32)
            if P:
                rows = (
                    pose.filter(
                        pl.col("pose_frame").is_between(pf_lo, pf_hi)
                        & pl.col("player_id").is_in(player_ids.tolist())
                    )
                    .join(near.lazy(), on=["pose_frame", "player_id"], how="semi")
                    .select("pose_frame", "player_id", "kp", "x_cm", "y_cm", "z_cm", "p90_err_mm")
                    .collect()
                )
                fi, ok = _index(instants, rows["pose_frame"].to_numpy())
                pi = np.searchsorted(player_ids, rows["player_id"].to_numpy())
                ki = kp_lookup[rows["kp"].to_numpy()]
                fi, pi, ki = fi[ok], pi[ok], ki[ok]
                xyz = np.stack(
                    [rows[c].to_numpy()[ok] for c in ("x_cm", "y_cm", "z_cm")], axis=1
                ).astype(np.float32) / np.float32(CM_PER_M)
                pose_arr[fi, pi, ki] = xyz
                p90 = rows["p90_err_mm"].cast(pl.Float32).fill_null(np.nan).to_numpy()[ok]
                err[fi, pi, ki] = p90 / np.float32(MM_PER_M)
                pose_arr[..., :2] *= np.float32(sign)
        else:
            pose_arr = np.empty((F, P, 0, 3), dtype=np.float32)
            err = np.empty((F, P, 0), dtype=np.float32)

        ball_arr = np.full((F, 3), np.nan, dtype=np.float32)
        detected = np.zeros(F, dtype=bool)
        if ball.height:
            bi, ok = _index(instants, ball[key].to_numpy())
            bi = bi[ok]
            for axis, c in enumerate(("x_cm", "y_cm", "z_cm")):
                cm = ball[c].cast(pl.Float32).fill_null(np.nan).to_numpy()[ok]
                ball_arr[bi, axis] = cm / np.float32(CM_PER_M)
            ball_arr[:, :2] *= np.float32(sign)
            detected[bi] = ball["is_detected"].fill_null(False).to_numpy()[ok]
            located = np.zeros(F, dtype=bool)
            located[bi] = ball["x_cm"].is_not_null().to_numpy()[ok]
            ball_arr[located & ~detected & np.isnan(ball_arr[:, 2]), 2] = ball_fallback_z

        to_m = pl.lit(sign / CM_PER_M, dtype=pl.Float32)
        z_to_m = pl.lit(1 / CM_PER_M, dtype=pl.Float32)
        context = (
            pos.filter(pl.col("x_cm").is_not_null() & pl.col(key).is_in(instants.tolist()))
            .select(
                "frame",
                "pose_frame",
                "player_id",
                "team_id",
                (pl.col("x_cm").cast(pl.Float32) * to_m).alias("x_m"),
                (pl.col("y_cm").cast(pl.Float32) * to_m).alias("y_m"),
                (pl.col("z_cm").cast(pl.Float32) * z_to_m).alias("z_m"),
                "is_detected",
            )
            .sort(key, "player_id")
        )
        yield SequenceFrame(
            match_id=match_id,
            sequence_id=sid,
            period=int(row["period"]),
            attacking_team_id=int(row["attacking_team_id"]),
            defending_team_id=int(row["defending_team_id"]),
            possession_id=int(row["possession_id"]),
            frames=frames.astype(np.int32),
            pose_frames=pose_frames.astype(np.int32),
            attack_sign=sign,
            player_ids=player_ids,
            in_radius=in_radius,
            pose=pose_arr,
            err=err,
            kp_names=kp_names,
            tracking=context,
            ball=ball_arr,
            ball_detected=detected,
            usable=usable,
        )
