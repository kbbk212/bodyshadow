"""Bones: lengths, per-player medians (pass 1), deviation flags (pass 2), height estimate.

Segments come from `anthropometry.segments` (`name: [kp_a, kp_b, radius]`, provider joint names;
`headCentre` is the ear midpoint). A bone's *group* drops the side prefix (`l_thigh` → `thigh`);
`flag_bone` is a bitmask with one bit per group, in order of first appearance in the config.

Height: the metadata has none, so per player it is the median, over **upright** frames (slow,
torso near vertical), of the anchored top of the head
`max(z_nose, z_lEar, z_rEar) + head_top_above_ear_m`. Estimates outside
`pose.height_valid_range_m` are dropped (Phase 3a then falls back to bone lengths).
"""

import warnings
from collections.abc import Mapping

import numpy as np
import polars as pl

from bodyshadow.config import Config

VIRTUAL_POINTS = {"headCentre": ("lEar", "rEar")}
SIDE_PREFIXES = ("l_", "r_")
HEAD_TOP_JOINTS = ("nose", "lEar", "rEar")


def segment_list(segments: Mapping) -> list[tuple[str, str, str]]:
    """`(name, kp_a, kp_b)` per segment, in config order."""
    return [(name, str(v[0]), str(v[1])) for name, v in segments.items()]


def bone_group(name: str) -> str:
    return name[2:] if name[:2] in SIDE_PREFIXES else name


def group_bits(segment_names: list[str]) -> dict[str, int]:
    groups: dict[str, int] = {}
    for name in segment_names:
        groups.setdefault(bone_group(name), len(groups))
    if len(groups) > 8:
        raise ValueError(f"flag_bone is a uint8: at most 8 bone groups, got {list(groups)}")
    return groups


def point(pose: np.ndarray, name: str, kp_index: dict[str, int]) -> np.ndarray:
    """`(F, P, 3)` for a provider joint or a virtual point (NaN if an input is missing)."""
    if name in kp_index:
        return pose[:, :, kp_index[name]]
    if name in VIRTUAL_POINTS:
        a, b = VIRTUAL_POINTS[name]
        return 0.5 * (pose[:, :, kp_index[a]] + pose[:, :, kp_index[b]])
    raise KeyError(f"unknown joint or virtual point {name!r}")


def distal_joints(segment: tuple[str, str, str]) -> tuple[str, ...]:
    """Joints masked when a bone is flagged: the distal end (a virtual point's inputs).
    The torso has no distal end — its flag makes the frame unusable instead."""
    name, _, b = segment
    if bone_group(name) == "torso":
        return ()
    return VIRTUAL_POINTS.get(b, (b,))


def bone_lengths(
    pose: np.ndarray, kp_index: dict[str, int], segments: list[tuple[str, str, str]]
) -> np.ndarray:
    """Bone lengths `(F, P, B)` in metres."""
    F, P = pose.shape[:2]
    out = np.full((F, P, len(segments)), np.nan, dtype=np.float32)
    for i, (_, a, b) in enumerate(segments):
        out[:, :, i] = np.linalg.norm(point(pose, b, kp_index) - point(pose, a, kp_index), axis=-1)
    return out


def flag_bones(
    pose: np.ndarray,
    lengths: np.ndarray,
    medians: np.ndarray,
    max_dev_pct: float,
    segments: list[tuple[str, str, str]],
    kp_index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Mask the distal joint of every bone deviating more than `max_dev_pct` % from the player's
    median `medians (P, B)` (NaN median → never flagged).

    Returns (pose copy, `flag_bone (F, P)` uint8)."""
    bits = group_bits([s[0] for s in segments])
    with np.errstate(invalid="ignore", divide="ignore"):
        bad = np.abs(lengths - medians[None]) / medians[None] > max_dev_pct / 100.0
    out = pose.copy()
    flags = np.zeros(pose.shape[:2], dtype=np.uint8)
    for i, seg in enumerate(segments):
        hit = bad[:, :, i]
        flags |= hit.astype(np.uint8) << np.uint8(bits[bone_group(seg[0])])
        for joint in distal_joints(seg):
            out[:, :, kp_index[joint]][hit] = np.nan
    return out, flags


def head_top(pose: np.ndarray, kp_index: dict[str, int], above_ear_m: float) -> np.ndarray:
    """Top-of-head height `(F, P)`: highest of nose/ears plus `above_ear_m`."""
    idx = [kp_index[j] for j in HEAD_TOP_JOINTS if j in kp_index]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (np.nanmax(pose[:, :, idx, 2], axis=-1) + np.float32(above_ear_m)).astype(np.float32)


def upright_mask(
    pose: np.ndarray,
    speed: np.ndarray,
    kp_index: dict[str, int],
    max_speed_mps: float,
    max_tilt_deg: float,
) -> np.ndarray:
    """`(F, P)`: slower than `max_speed_mps` with the torso within `max_tilt_deg` of vertical."""
    torso = pose[:, :, kp_index["neck"]] - pose[:, :, kp_index["midHip"]]
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_tilt = torso[..., 2] / np.linalg.norm(torso, axis=-1)
        return (speed < max_speed_mps) & (cos_tilt >= np.cos(np.deg2rad(max_tilt_deg)))


def estimate_height(
    pose: np.ndarray, speed: np.ndarray, kp_index: dict[str, int], cfg: Config
) -> np.ndarray:
    """Per-player height `(P,)` from one array of frames (see module docstring)."""
    pc = cfg.pose
    top = head_top(pose, kp_index, pc.head_top_above_ear_m)
    up = upright_mask(
        pose, speed, kp_index, pc.height_upright_max_speed_mps, pc.height_upright_max_tilt_deg
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        h = np.nanmedian(np.where(up, top, np.nan), axis=0)
    lo, hi = pc.height_valid_range_m
    return np.where((h >= lo) & (h <= hi), h, np.nan).astype(np.float32)


def aggregate_medians(
    bone_samples: pl.LazyFrame,
    height_samples: pl.LazyFrame,
    segment_names: list[str],
    cfg: Config,
) -> pl.DataFrame:
    """Match-wide median and MAD per (player, bone), plus the per-player height estimate →
    the `player_bone_medians` table."""
    keys = ["match_id", "player_id", "bone"]
    med = bone_samples.group_by(keys).agg(
        pl.col("length_m").median().alias("median_m"), pl.len().alias("n")
    )
    mad = (
        bone_samples.join(med.select(*keys, "median_m"), on=keys)
        .group_by(keys)
        .agg((pl.col("length_m") - pl.col("median_m")).abs().median().alias("mad_m"))
    )
    lo, hi = cfg.pose.height_valid_range_m
    height = (
        height_samples.filter(pl.col("upright") & pl.col("head_top_m").is_not_null())
        .group_by("match_id", "player_id")
        .agg(pl.col("head_top_m").median().alias("h"))
        .select(
            "match_id",
            "player_id",
            pl.when(pl.col("h").is_between(lo, hi)).then(pl.col("h")).alias("height_est_m"),
        )
    )
    names = dict(enumerate(segment_names))
    return (
        med.join(mad, on=keys)
        .join(height, on=["match_id", "player_id"], how="left")
        .select(
            pl.col("match_id").cast(pl.Int32),
            pl.col("player_id").cast(pl.Int32),
            pl.col("bone")
            .cast(pl.Int64)
            .replace_strict(names, return_dtype=pl.String)
            .cast(pl.Categorical),
            pl.col("median_m").cast(pl.Float32),
            pl.col("mad_m").cast(pl.Float32),
            pl.col("n").cast(pl.Int32),
            pl.col("height_est_m").cast(pl.Float32),
        )
        .sort("player_id", "bone")
        .collect(engine="streaming")
    )
