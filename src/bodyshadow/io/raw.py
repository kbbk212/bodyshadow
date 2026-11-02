"""Streaming readers for the SkillCorner open-data files.

Each reader yields columnar batches as polars DataFrames already in the on-disk dtypes of
`io/schemas.py` (int16 centimetres, raw orientation). Nothing reads a whole tracking or pose file
into memory: JSONL is parsed line by line, and pose is streamed straight out of its zip.

Frames without a `period` (before kick-off, between halves) carry no players and are skipped; the
count is reported by the batch iterators via `ReadStats`.
"""

import json
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from bodyshadow.io.joints import KP_ID
from bodyshadow.io.schemas import BALL_ID

LFS_POINTER_PREFIX = b"version https://git-lfs"
CORNERS = ("tl", "tr", "bl", "br")
CORNER_KEYS = {
    "tl": ("x_top_left", "y_top_left"),
    "tr": ("x_top_right", "y_top_right"),
    "bl": ("x_bottom_left", "y_bottom_left"),
    "br": ("x_bottom_right", "y_bottom_right"),
}


class RawFormatError(ValueError):
    """A raw file is not what the reader expects (e.g. an LFS pointer instead of data)."""


@dataclass
class ReadStats:
    frames_read: int = 0
    frames_skipped_no_period: int = 0
    player_frames: int = 0
    player_frames_with_joints: int = 0
    joint_rows: int = 0
    unknown_joints: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# Helpers


def assert_not_lfs_pointer(path: Path) -> None:
    with path.open("rb") as fh:
        if fh.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
            raise RawFormatError(
                f"{path} is a Git LFS pointer, not data — re-run scripts/fetch_data.py"
            )


def _cm(values: list) -> pl.Series:
    """Metres (floats with None) → int16 centimetres, rounded, null-preserving."""
    s = pl.Series(values, dtype=pl.Float64)
    return (s * 100.0).round(0).cast(pl.Int16, strict=True)


def _cm32(values: list) -> pl.Series:
    """Like `_cm` but int32: camera-footprint corners can project hundreds of metres off the
    pitch (toward the horizon), beyond int16 centimetres."""
    s = pl.Series(values, dtype=pl.Float64)
    return (s * 100.0).round(0).cast(pl.Int32, strict=True)


def read_match_meta(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def period_starts(meta: dict) -> dict[int, int]:
    return {int(p["period"]): int(p["start_frame"]) for p in meta["match_periods"]}


def _hms_to_s(value: str | None) -> float | None:
    if not value:
        return None
    h, m, s = value.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


# ---------------------------------------------------------------------------------------------
# match.json


def players_table(meta: dict) -> pl.DataFrame:
    rows = []
    for p in meta["players"]:
        role = p.get("player_role") or {}
        rows.append(
            {
                "match_id": int(meta["id"]),
                "player_id": int(p["id"]),
                "trackable_object": int(p["trackable_object"]),
                "team_id": int(p["team_id"]),
                "number": p.get("number"),
                "role_name": role.get("name"),
                "role_acronym": role.get("acronym"),
                "position_group": role.get("position_group"),
                "is_gk": (role.get("name") or "").lower() == "goalkeeper",
                "start_s": _hms_to_s(p.get("start_time")),
                "end_s": _hms_to_s(p.get("end_time")),
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "match_id": pl.Int32,
            "player_id": pl.Int32,
            "trackable_object": pl.Int32,
            "team_id": pl.Int32,
            "number": pl.Int16,
            "role_name": pl.Categorical,
            "role_acronym": pl.Categorical,
            "position_group": pl.Categorical,
            "is_gk": pl.Boolean,
            "start_s": pl.Float32,
            "end_s": pl.Float32,
        },
    )


def match_meta_table(meta: dict) -> pl.DataFrame:
    periods = {int(p["period"]): p for p in meta["match_periods"]}
    sides = meta["home_team_side"]
    return pl.DataFrame(
        {
            "match_id": [int(meta["id"])],
            "home_team_id": [int(meta["home_team"]["id"])],
            "away_team_id": [int(meta["away_team"]["id"])],
            "pitch_length_m": [float(meta["pitch_length"])],
            "pitch_width_m": [float(meta["pitch_width"])],
            "home_side_p1": [sides[0]],
            "home_side_p2": [sides[1]],
            "p1_start_frame": [int(periods[1]["start_frame"])],
            "p1_end_frame": [int(periods[1]["end_frame"])],
            "p2_start_frame": [int(periods[2]["start_frame"])],
            "p2_end_frame": [int(periods[2]["end_frame"])],
        },
        schema={
            "match_id": pl.Int32,
            "home_team_id": pl.Int32,
            "away_team_id": pl.Int32,
            "pitch_length_m": pl.Float32,
            "pitch_width_m": pl.Float32,
            "home_side_p1": pl.Categorical,
            "home_side_p2": pl.Categorical,
            "p1_start_frame": pl.Int32,
            "p1_end_frame": pl.Int32,
            "p2_start_frame": pl.Int32,
            "p2_end_frame": pl.Int32,
        },
    )


# ---------------------------------------------------------------------------------------------
# Tracking JSONL (10 fps)


@dataclass
class TrackingBatch:
    tracking: pl.DataFrame
    ball: pl.DataFrame
    frame_meta: pl.DataFrame


def iter_tracking_batches(
    path: Path, match_id: int, starts: dict[int, int], fps: float, batch_frames: int,
    stats: ReadStats | None = None,
) -> Iterator[TrackingBatch]:  # fmt: skip
    """Stream a tracking file as batches of `batch_frames` frames."""
    path = Path(path)
    assert_not_lfs_pointer(path)
    stats = stats if stats is not None else ReadStats()
    buf = _TrackingBuffer()
    with path.open("rb") as fh:
        for line in fh:
            rec = json.loads(line)
            stats.frames_read += 1
            period = rec.get("period")
            if period is None:
                stats.frames_skipped_no_period += 1
                continue
            buf.add(rec, int(period), (rec["frame"] - starts[int(period)]) / fps, stats)
            if buf.n_frames >= batch_frames:
                yield buf.flush(match_id)
    if buf.n_frames:
        yield buf.flush(match_id)


class _TrackingBuffer:
    def __init__(self):
        self._reset()

    def _reset(self):
        self.n_frames = 0
        self.p = {k: [] for k in ("period", "frame", "t_s", "player_id", "x", "y", "det")}
        self.b = {k: [] for k in ("period", "frame", "t_s", "x", "y", "z", "det")}
        self.m = {k: [] for k in ("period", "frame", "pos_pid", "pos_group")}
        self.cam = {f"{a}_{c}": [] for c in CORNERS for a in ("x", "y")}

    def add(self, rec: dict, period: int, t: float, stats: ReadStats) -> None:
        frame = rec["frame"]
        self.n_frames += 1
        players = rec.get("player_data") or []
        stats.player_frames += len(players)
        p = self.p
        for pl_ in players:
            p["period"].append(period)
            p["frame"].append(frame)
            p["t_s"].append(t)
            p["player_id"].append(pl_["player_id"])
            p["x"].append(pl_.get("x"))
            p["y"].append(pl_.get("y"))
            p["det"].append(pl_.get("is_detected"))
        ball = rec.get("ball_data") or {}
        b = self.b
        b["period"].append(period)
        b["frame"].append(frame)
        b["t_s"].append(t)
        b["x"].append(ball.get("x"))
        b["y"].append(ball.get("y"))
        b["z"].append(ball.get("z"))
        b["det"].append(ball.get("is_detected"))
        poss = rec.get("possession") or {}
        m = self.m
        m["period"].append(period)
        m["frame"].append(frame)
        m["pos_pid"].append(poss.get("player_id"))
        m["pos_group"].append(poss.get("group"))
        corners = rec.get("image_corners_projection") or {}
        for c in CORNERS:
            kx, ky = CORNER_KEYS[c]
            self.cam[f"x_{c}"].append(corners.get(kx))
            self.cam[f"y_{c}"].append(corners.get(ky))

    def flush(self, match_id: int) -> TrackingBatch:
        p, b, m = self.p, self.b, self.m
        n_p, n_f = len(p["frame"]), len(b["frame"])
        tracking = pl.DataFrame(
            {
                "match_id": pl.Series([match_id] * n_p, dtype=pl.Int32),
                "period": pl.Series(p["period"], dtype=pl.Int8),
                "frame": pl.Series(p["frame"], dtype=pl.Int32),
                "t_s": pl.Series(p["t_s"], dtype=pl.Float32),
                "player_id": pl.Series(p["player_id"], dtype=pl.Int32),
                "x_cm": _cm(p["x"]),
                "y_cm": _cm(p["y"]),
                "is_detected": pl.Series(p["det"], dtype=pl.Boolean),
            }
        ).sort(["frame", "player_id"])
        ball = pl.DataFrame(
            {
                "match_id": pl.Series([match_id] * n_f, dtype=pl.Int32),
                "period": pl.Series(b["period"], dtype=pl.Int8),
                "frame": pl.Series(b["frame"], dtype=pl.Int32),
                "t_s": pl.Series(b["t_s"], dtype=pl.Float32),
                "x_cm": _cm(b["x"]),
                "y_cm": _cm(b["y"]),
                "z_cm": _cm(b["z"]),
                "is_detected": pl.Series(b["det"], dtype=pl.Boolean),
            }
        )
        meta_cols = {
            "match_id": pl.Series([match_id] * n_f, dtype=pl.Int32),
            "period": pl.Series(m["period"], dtype=pl.Int8),
            "frame": pl.Series(m["frame"], dtype=pl.Int32),
            "possession_player_id": pl.Series(m["pos_pid"], dtype=pl.Int32),
            "possession_group": pl.Series(m["pos_group"], dtype=pl.String).cast(pl.Categorical),
        }
        for c in CORNERS:
            meta_cols[f"cam_x_{c}"] = _cm32(self.cam[f"x_{c}"])
            meta_cols[f"cam_y_{c}"] = _cm32(self.cam[f"y_{c}"])
        frame_meta = pl.DataFrame(meta_cols)
        self._reset()
        return TrackingBatch(tracking, ball, frame_meta)


# ---------------------------------------------------------------------------------------------
# Pose JSONL inside a zip (25 fps)


@dataclass
class PoseBatch:
    pose: pl.DataFrame
    pose_tracking: pl.DataFrame


def iter_pose_records(zip_path: Path) -> Iterator[dict]:
    """Decoded pose records, streamed from the zip without extracting it."""
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        # The provider's zips also carry macOS resource forks (`__MACOSX/._<name>.jsonl`); the data
        # member is named like the archive, as in SkillCorner's own `iter_match`.
        members = [
            n for n in zf.namelist()
            if n.endswith(".jsonl") and not n.startswith("__MACOSX/")
            and not Path(n).name.startswith("._")
        ]  # fmt: skip
        if len(members) != 1:
            raise RawFormatError(f"{zip_path}: expected one .jsonl member, found {members}")
        with zf.open(members[0]) as fh:
            for line in fh:
                yield json.loads(line)


def iter_pose_batches(
    records: Iterator[dict], match_id: int, batch_frames: int, stats: ReadStats | None = None
) -> Iterator[PoseBatch]:
    """Long-format joints (`pose`) + 25 fps positions (`pose_tracking`), `batch_frames` at a time.

    Null-joint player-frames produce no `pose` rows; their positions stay in `pose_tracking` with
    `has_joints = false`. Joints not in `io/joints.JOINTS` are counted in `stats.unknown_joints`.
    """
    stats = stats if stats is not None else ReadStats()
    buf = _PoseBuffer()
    for rec in records:
        stats.frames_read += 1
        period = rec.get("period")
        if period is None:
            stats.frames_skipped_no_period += 1
            continue
        buf.add(rec, int(period), stats)
        if buf.n_frames >= batch_frames:
            yield buf.flush(match_id)
    if buf.n_frames:
        yield buf.flush(match_id)


class _PoseBuffer:
    def __init__(self):
        self._reset()

    def _reset(self):
        self.n_frames = 0
        self.j = {k: [] for k in ("period", "pf", "pid", "kp", "x", "y", "z", "err")}
        self.t = {k: [] for k in ("period", "pf", "pid", "x", "y", "z", "det", "has")}

    def add(self, rec: dict, period: int, stats: ReadStats) -> None:
        pf = rec["frame"]
        self.n_frames += 1
        j, t = self.j, self.t
        ball = rec.get("ball_data") or {}
        for k, v in (
            ("period", period), ("pf", pf), ("pid", BALL_ID), ("x", ball.get("x")),
            ("y", ball.get("y")), ("z", ball.get("z")), ("det", ball.get("is_detected")),
            ("has", False),
        ):  # fmt: skip
            t[k].append(v)
        for p in rec.get("player_data") or []:
            pid = p["player_id"]
            joints = p.get("joints")
            stats.player_frames += 1
            t["period"].append(period)
            t["pf"].append(pf)
            t["pid"].append(pid)
            t["x"].append(p.get("x"))
            t["y"].append(p.get("y"))
            t["z"].append(None)
            t["det"].append(p.get("is_detected"))
            t["has"].append(bool(joints))
            if not joints:
                continue
            stats.player_frames_with_joints += 1
            for name, jd in joints.items():
                kp = KP_ID.get(name)
                if kp is None:
                    stats.unknown_joints[name] = stats.unknown_joints.get(name, 0) + 1
                    continue
                xyz = jd["xyz"]
                err = jd.get("p90_mae_cm")
                j["period"].append(period)
                j["pf"].append(pf)
                j["pid"].append(pid)
                j["kp"].append(kp)
                j["x"].append(xyz[0])
                j["y"].append(xyz[1])
                j["z"].append(xyz[2])
                j["err"].append(None if err is None else round(err * 10.0))
                stats.joint_rows += 1

    def flush(self, match_id: int) -> PoseBatch:
        j, t = self.j, self.t
        n_j, n_t = len(j["pf"]), len(t["pf"])
        pose = pl.DataFrame(
            {
                "match_id": pl.Series([match_id] * n_j, dtype=pl.Int32),
                "period": pl.Series(j["period"], dtype=pl.Int8),
                "pose_frame": pl.Series(j["pf"], dtype=pl.Int32),
                "player_id": pl.Series(j["pid"], dtype=pl.Int32),
                "kp": pl.Series(j["kp"], dtype=pl.Int8),
                "x_cm": _cm(j["x"]),
                "y_cm": _cm(j["y"]),
                "z_cm": _cm(j["z"]),
                "p90_err_mm": pl.Series(j["err"], dtype=pl.UInt16),
            }
        ).sort(["pose_frame", "player_id", "kp"])
        pose_tracking = pl.DataFrame(
            {
                "match_id": pl.Series([match_id] * n_t, dtype=pl.Int32),
                "period": pl.Series(t["period"], dtype=pl.Int8),
                "pose_frame": pl.Series(t["pf"], dtype=pl.Int32),
                "player_id": pl.Series(t["pid"], dtype=pl.Int32),
                "x_cm": _cm(t["x"]),
                "y_cm": _cm(t["y"]),
                "z_cm": _cm(t["z"]),
                "is_detected": pl.Series(t["det"], dtype=pl.Boolean),
                "has_joints": pl.Series(t["has"], dtype=pl.Boolean),
            }
        ).sort(["pose_frame", "player_id"])
        self._reset()
        return PoseBatch(pose, pose_tracking)


# ---------------------------------------------------------------------------------------------
# Events and phases CSV (small: read whole, then type)

_BOOL = {"True": True, "False": False}


def _to_bool(col: str) -> pl.Expr:
    return pl.col(col).replace_strict(_BOOL, default=None, return_dtype=pl.Boolean)


def _f(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Float64, strict=True)


def _cm_col(col: str) -> pl.Expr:
    return (_f(col) * 100.0).round(0).cast(pl.Int16, strict=True)


def _int(col: str, dt=pl.Int32) -> pl.Expr:
    # some id columns arrive as "123.0" in the CSV
    return pl.col(col).cast(pl.Float64, strict=True).cast(dt, strict=True)


def read_events(path: Path, match_id: int, y_mirror: bool = False) -> pl.DataFrame:
    """Curated, typed subset of `*_dynamic_events.csv` (coordinates stay attack-normalised)."""
    raw = pl.read_csv(path, infer_schema_length=0)
    df = raw.select(
        pl.lit(match_id, dtype=pl.Int32).alias("match_id"),
        pl.col("event_id").cast(pl.String),
        _int("index").alias("event_index"),
        pl.col("event_type").cast(pl.Categorical),
        pl.col("event_subtype").cast(pl.Categorical),
        _int("period", pl.Int8),
        _int("frame_start"),
        _int("frame_end"),
        _int("player_id"),
        _int("team_id"),
        _int("phase_index"),
        _cm_col("x_start").alias("x_start_cm"),
        _cm_col("y_start").alias("y_start_cm"),
        _cm_col("x_end").alias("x_end_cm"),
        _cm_col("y_end").alias("y_end_cm"),
        pl.col("end_type").cast(pl.Categorical),
        pl.col("start_type").cast(pl.Categorical),
        pl.col("game_interruption_before").cast(pl.Categorical),
        pl.col("game_interruption_after").cast(pl.Categorical),
        pl.col("pass_outcome").cast(pl.Categorical),
        _int("player_targeted_id"),
        _cm_col("player_targeted_x_reception").alias("targeted_x_reception_cm"),
        _cm_col("player_targeted_y_reception").alias("targeted_y_reception_cm"),
        _to_bool("high_pass"),
        _f("pass_distance").cast(pl.Float32).alias("pass_distance_m"),
        _f("pass_angle").cast(pl.Float32),
        _f("player_targeted_xpass_completion").cast(pl.Float32).alias("xpass_completion"),
        _to_bool("is_header"),
        _to_bool("one_touch"),
        _to_bool("lead_to_shot"),
        _to_bool("lead_to_goal"),
        _to_bool("fully_extrapolated"),
        _to_bool("is_pass_reception_matched"),
        # on_ball_engagement fields (phase 7c): outcomes and descriptors only, never covariates.
        # `angle_of_engagement` stays in the provider frame (no y mirror applies to an angle here).
        _int("player_in_possession_id"),
        pl.col("associated_player_possession_event_id").cast(pl.String),
        _to_bool("force_backward"),
        _to_bool("beaten_by_possession"),
        _to_bool("beaten_by_movement"),
        _to_bool("stop_possession_danger"),
        _to_bool("reduce_possession_danger"),
        pl.col("pressing_chain_end_type").cast(pl.Categorical),
        _to_bool("goal_side_start"),
        _f("angle_of_engagement").cast(pl.Float32),
        _f("interplayer_distance_start").cast(pl.Float32).alias("interplayer_distance_start_m"),
        # off_ball_run fields (phase 7j): outcomes and descriptors only, never covariates
        _f("duration").cast(pl.Float32).alias("duration_s"),
        _to_bool("targeted"),
        _to_bool("received"),
        _to_bool("dangerous"),
    )
    if y_mirror:
        ycols = ["y_start_cm", "y_end_cm", "targeted_y_reception_cm"]
        df = df.with_columns([(-pl.col(c)).alias(c) for c in ycols])
    return df


def read_phases(path: Path, match_id: int) -> pl.DataFrame:
    raw = pl.read_csv(path, infer_schema_length=0)
    return raw.select(
        pl.lit(match_id, dtype=pl.Int32).alias("match_id"),
        _int("index").alias("phase_index"),
        _int("period", pl.Int8),
        _int("frame_start"),
        _int("frame_end"),
        _int("team_in_possession_id"),
        pl.col("team_in_possession_phase_type").cast(pl.Categorical).alias("phase_type"),
        pl.col("team_out_of_possession_phase_type").cast(pl.Categorical).alias("oop_phase_type"),
        _to_bool("team_possession_lead_to_shot").alias("lead_to_shot"),
        _to_bool("team_possession_lead_to_goal").alias("lead_to_goal"),
        _to_bool("team_possession_loss_in_phase").alias("team_possession_loss"),
    )


# ---------------------------------------------------------------------------------------------
# Layout


@dataclass(frozen=True)
class MatchFiles:
    match_id: int
    match_json: Path
    tracking: Path
    events: Path
    phases: Path
    pose_zip: Path | None


def match_files(raw_root: Path, match_id: int, pose_dir: str = "bodypose") -> MatchFiles:
    d = Path(raw_root) / "matches" / str(match_id)
    pose = Path(raw_root) / pose_dir / "raw" / f"{match_id}.jsonl.zip"
    return MatchFiles(
        match_id=match_id,
        match_json=d / f"{match_id}_match.json",
        tracking=d / f"{match_id}_tracking_extrapolated.jsonl",
        events=d / f"{match_id}_dynamic_events.csv",
        phases=d / f"{match_id}_phases_of_play.csv",
        pose_zip=pose if pose.exists() else None,
    )


def list_match_ids(raw_root: Path) -> list[int]:
    matches = json.loads((Path(raw_root) / "matches.json").read_text(encoding="utf-8"))
    return sorted(int(m["id"]) for m in matches)
