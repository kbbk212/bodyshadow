"""Pose cleaning pipeline for one sequence (phase 2).

Order of operations:

    raw pose (25 fps, one sequence, normalised; player-frames without joints are all-NaN)
      1. error mask            joints with p90_mae > pose.max_joint_err_cm -> NaN
      2. ground anchoring      z -= rolling median of the lowest foot joint, per player;
                               player-frames with no foot joint in the window -> NaN (REQUIRED, q11)
      3. limb-swap repair      before anything relies on continuity or left/right identity
      4. bone-length flag      distal joint of a bone > N % off the player's median -> NaN
      5. gap interpolation     NaN runs <= pose.max_gap_frames filled linearly
      6. Savitzky-Golay smooth per contiguous run
      7. decimate to 5 Hz      pose_frame % 5 == 0 -> keyed by the tracking frame

Why this order: the error mask removes joints we would otherwise anchor or smooth on. Anchoring uses
the lowest of *both* feet, so it is insensitive to left/right swaps and can precede the repair; it
only shifts z and leaves bone lengths untouched. Swaps corrupt both bone checks and smoothing, so
they go next. Bone flags create NaNs, which must exist before interpolation. Savitzky-Golay needs
contiguous samples, so interpolation (short gaps only) precedes smoothing. Cleaning runs at the
pose rate and decimates last: an 11-frame window at 25 fps spans 0.44 s, at 5 Hz it would span 2 s.

A defender-frame is **usable** iff every `pose.core_joints` joint and every endpoint of
`pose.usable_segments` (torso and both thighs — the Phase 3a geometry rule) is present after
cleaning, none of those segments is bone-flagged, and it has a valid ground offset.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.io.joints import FOOT_JOINTS, KP_ID
from bodyshadow.io.stream import SequenceFrame
from bodyshadow.pose.bones import (
    bone_group,
    bone_lengths,
    flag_bones,
    group_bits,
    head_top,
    segment_list,
    upright_mask,
)
from bodyshadow.pose.error import mask_high_error
from bodyshadow.pose.ground import anchor, ground_offsets, odd_window
from bodyshadow.pose.interpolate import interpolate_gaps
from bodyshadow.pose.smooth import smooth_savgol
from bodyshadow.pose.swap import repair_limb_swaps

CM_PER_M = 100.0
MM_PER_M = 1000.0
ALIGN_STEP = 5  # pose frames per aligned tracking frame pair: pose_frame = 2.5 x frame


@dataclass
class CleanResult:
    rows: pl.DataFrame  # pose_clean
    coverage: pl.DataFrame  # pose_coverage
    bone_cv: pl.DataFrame  # bone_cv
    raw: np.ndarray | None = None  # (F, P, K, 3) input pose, with keep_intermediate
    clean: np.ndarray | None = None  # (F, P, K, 3) after step 6, with keep_intermediate


def kp_index(names: tuple[str, ...]) -> dict[str, int]:
    return {n: i for i, n in enumerate(names)}


def aligned(sf: SequenceFrame) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the 5 Hz instants in `sf` and their tracking frames."""
    a = np.flatnonzero(sf.pose_frames % ALIGN_STEP == 0)
    return a, (sf.pose_frames[a] * 2 // 5).astype(np.int32)


def player_positions(sf: SequenceFrame, pose_fps: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalised player positions `(F, P, 2)` and speed `(F, P)` (central difference, m/s)."""
    F, P = sf.pose_frames.size, sf.player_ids.size
    xy = np.full((F, P, 2), np.nan, dtype=np.float32)
    t = sf.tracking.filter(pl.col("player_id").is_in(sf.player_ids.tolist()))
    if t.height:
        pf = t["pose_frame"].to_numpy()
        fi = np.searchsorted(sf.pose_frames, pf)
        ok = fi < F
        ok[ok] = sf.pose_frames[fi[ok]] == pf[ok]
        pi = np.searchsorted(sf.player_ids, t["player_id"].to_numpy())
        xy[fi[ok], pi[ok], 0] = t["x_m"].to_numpy()[ok]
        xy[fi[ok], pi[ok], 1] = t["y_m"].to_numpy()[ok]
    speed = np.full((F, P), np.nan, dtype=np.float32)
    if F >= 3:
        dt = (sf.pose_frames[2:] - sf.pose_frames[:-2]).astype(np.float32) / np.float32(pose_fps)
        speed[1:-1] = np.linalg.norm(xy[2:] - xy[:-2], axis=-1) / dt[:, None]
    return xy, speed


def medians_matrix(
    player_ids: np.ndarray, medians: pl.DataFrame | None, segment_names: list[str]
) -> np.ndarray:
    """`(P, B)` median bone lengths from the `player_bone_medians` table (NaN where unknown)."""
    out = np.full((player_ids.size, len(segment_names)), np.nan, dtype=np.float32)
    if medians is None or medians.height == 0:
        return out
    col = {n: i for i, n in enumerate(segment_names)}
    row = {int(p): i for i, p in enumerate(player_ids)}
    for pid, bone, med in medians.select(
        "player_id", pl.col("bone").cast(pl.String), "median_m"
    ).iter_rows():
        if pid in row and bone in col:
            out[row[pid], col[bone]] = med
    return out


def _scaled(name: str, values_m: np.ndarray, scale: float, dtype: pl.DataType) -> pl.Series:
    """Metres → rounded integer units; NaN → null; overflow raises (strict cast)."""
    s = pl.Series(
        name, np.asarray(values_m, dtype=np.float32) * np.float32(scale), dtype=pl.Float32
    )
    return s.fill_nan(None).round(0).cast(dtype, strict=True)


def _all_present(pose: np.ndarray, idx: list[int]) -> np.ndarray:
    return ~np.isnan(pose[:, :, idx, 0]).any(axis=-1)


@dataclass
class _Early:
    kpi: dict[str, int]
    segments: list[tuple[str, str, str]]
    after_error: np.ndarray
    offsets: np.ndarray
    ground_ok: np.ndarray
    pose: np.ndarray  # after swap repair
    swapped: np.ndarray


def _early_steps(sf: SequenceFrame, cfg: Config) -> _Early:
    """Steps 1–3, shared by pass 1 (bone samples) and pass 2 (cleaning)."""
    pc = cfg.pose
    kpi = kp_index(sf.kp_names)
    after_error = mask_high_error(sf.pose, sf.err, pc.max_joint_err_cm / CM_PER_M)
    foot_idx = [kpi[j] for j in FOOT_JOINTS if j in kpi]
    window = odd_window(pc.ground_window_s * int(cfg.data.pose_fps))
    offsets = ground_offsets(
        after_error,
        foot_idx,
        window,
        pc.ground_joint_height_m,
        pc.ground_anchor,
        float(pc.ground_max_abs_offset_m),
    )
    ground_ok = np.isfinite(offsets)
    anchored = anchor(after_error, offsets)
    anchored[~ground_ok] = np.nan
    repaired, swapped = repair_limb_swaps(
        anchored, kpi, pc.swap_cost_margin, int(pc.swap_min_joints)
    )
    return _Early(
        kpi,
        segment_list(cfg.anthropometry.segments),
        after_error,
        offsets,
        ground_ok,
        repaired,
        swapped,
    )


def bone_and_height_samples(sf: SequenceFrame, cfg: Config) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Pass 1: `bone_samples` and `height_samples` rows for one sequence (5 Hz, in-radius)."""
    pc = cfg.pose
    e = _early_steps(sf, cfg)
    a, frames = aligned(sf)
    A = e.pose[a]
    inr = sf.in_radius[a]
    lengths = bone_lengths(A, e.kpi, e.segments)
    fi, pi, bi = np.nonzero(np.isfinite(lengths) & inr[:, :, None])
    bones = pl.DataFrame(
        [
            pl.Series("match_id", np.full(fi.size, sf.match_id, dtype=np.int32)),
            pl.Series("frame", frames[fi]),
            pl.Series("player_id", sf.player_ids[pi]),
            pl.Series("bone", bi.astype(np.int8)),
            pl.Series("length_m", lengths[fi, pi, bi]),
        ]
    )
    _, speed = player_positions(sf, int(cfg.data.pose_fps))
    up = upright_mask(
        A, speed[a], e.kpi, pc.height_upright_max_speed_mps, pc.height_upright_max_tilt_deg
    )
    top = head_top(A, e.kpi, pc.head_top_above_ear_m)
    top_raw = head_top(e.after_error[a], e.kpi, pc.head_top_above_ear_m)
    hi, hp = np.nonzero(inr & (np.isfinite(top) | np.isfinite(top_raw)))
    heights = pl.DataFrame(
        [
            pl.Series("match_id", np.full(hi.size, sf.match_id, dtype=np.int32)),
            pl.Series("frame", frames[hi]),
            pl.Series("player_id", sf.player_ids[hp]),
            pl.Series("upright", up[hi, hp]),
            pl.Series("head_top_m", top[hi, hp]).fill_nan(None),
            pl.Series("head_top_raw_m", top_raw[hi, hp]).fill_nan(None),
        ]
    )
    return bones, heights


def clean_sequence(
    sf: SequenceFrame,
    medians: pl.DataFrame | None,
    cfg: Config,
    keep_intermediate: bool = False,
) -> CleanResult:
    """Pass 2: steps 1–7 for one sequence → `pose_clean`, `pose_coverage` and `bone_cv` rows."""
    pc = cfg.pose
    e = _early_steps(sf, cfg)
    seg_names = [s[0] for s in e.segments]
    medians_pb = medians_matrix(sf.player_ids, medians, seg_names)
    lengths = bone_lengths(e.pose, e.kpi, e.segments)
    flagged, flags = flag_bones(
        e.pose, lengths, medians_pb, pc.bone_length_max_dev_pct, e.segments, e.kpi
    )
    filled_pose, filled = interpolate_gaps(flagged, int(pc.max_gap_frames))
    clean = smooth_savgol(filled_pose, int(pc.savgol_window_frames), int(pc.savgol_polyorder))

    a, frames = aligned(sf)
    A = clean[a]
    kp_ids = np.array([KP_ID[n] for n in sf.kp_names], dtype=np.int8)

    # --- pose_clean rows
    fi, pi, ki = np.nonzero(~np.isnan(A[..., 0]))
    xyz = A[fi, pi, ki]
    was_filled = filled[a][fi, pi, ki]
    err = np.where(was_filled, np.nan, sf.err[a][fi, pi, ki])
    rows = pl.DataFrame(
        [
            pl.Series("match_id", np.full(fi.size, sf.match_id, dtype=np.int32)),
            pl.Series("frame", frames[fi]),
            pl.Series("player_id", sf.player_ids[pi]),
            pl.Series("kp", kp_ids[ki]),
            _scaled("x_cm", xyz[:, 0], CM_PER_M, pl.Int16),
            _scaled("y_cm", xyz[:, 1], CM_PER_M, pl.Int16),
            _scaled("z_cm", xyz[:, 2], CM_PER_M, pl.Int16),
            _scaled("p90_err_mm", err, MM_PER_M, pl.UInt16),
            pl.Series("flag_bone", flags[a][fi, pi]),
            pl.Series("flag_swap", e.swapped[a][fi, pi]),
            pl.Series("interpolated", was_filled),
            _scaled("ground_offset_cm", e.offsets[a][fi, pi], CM_PER_M, pl.Int16),
        ]
    ).sort("frame", "player_id", "kp")

    # --- pose_coverage rows (every in-radius defender-frame, usable or not)
    known = set(seg_names)
    unknown = [s for s in pc.usable_segments if s not in known]
    if unknown:
        raise ValueError(f"pose.usable_segments not in anthropometry.segments: {unknown}")
    use_segs = [s for s in e.segments if s[0] in set(pc.usable_segments)]
    core = [e.kpi[j] for j in pc.core_joints]
    use_joints = sorted(set(core) | {e.kpi[j] for s in use_segs for j in s[1:]})
    bits = group_bits(seg_names)
    use_bits = np.uint8(0)
    for s in use_segs:
        use_bits |= np.uint8(1 << bits[bone_group(s[0])])
    raw_a = sf.pose[a]
    ground_ok = e.ground_ok[a]
    bone_ok = (flags[a] & use_bits) == 0
    usable = _all_present(A, use_joints) & ground_ok & bone_ok
    xy, _ = player_positions(sf, int(cfg.data.pose_fps))
    xy_a = xy[a]
    dist = np.linalg.norm(xy_a - sf.ball[a][:, None, :2], axis=-1)
    ci, cp = np.nonzero(sf.in_radius[a])
    coverage = pl.DataFrame(
        [
            pl.Series("match_id", np.full(ci.size, sf.match_id, dtype=np.int32)),
            pl.Series("frame", frames[ci]),
            pl.Series("player_id", sf.player_ids[cp]),
            _scaled("x_cm", xy_a[ci, cp, 0], CM_PER_M, pl.Int16),
            _scaled("y_cm", xy_a[ci, cp, 1], CM_PER_M, pl.Int16),
            pl.Series("attack_sign", np.full(ci.size, sf.attack_sign, dtype=np.int8)),
            pl.Series("dist_ball_m", dist[ci, cp].astype(np.float32)).fill_nan(None),
            pl.Series("has_joints", ~np.isnan(raw_a[..., 0]).all(axis=-1)[ci, cp]),
            pl.Series("core_raw_ok", _all_present(raw_a, core)[ci, cp]),
            pl.Series("error_ok", _all_present(e.after_error[a], core)[ci, cp]),
            pl.Series("ground_ok", ground_ok[ci, cp]),
            pl.Series("bone_ok", bone_ok[ci, cp]),
            pl.Series("usable", usable[ci, cp]),
        ]
    )

    # --- bone_cv sums: raw vs cleaned bone lengths, all samples and same frames only
    len_raw = bone_lengths(raw_a, e.kpi, e.segments)
    len_clean = bone_lengths(A, e.kpi, e.segments)
    has_raw, has_clean = np.isfinite(len_raw), np.isfinite(len_clean)
    both = has_raw & has_clean

    def sums(lengths: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        v = np.where(mask, lengths, 0).astype(np.float32)
        return mask.sum(axis=0).astype(np.int32), v.sum(axis=0), (v * v).sum(axis=0)

    n_raw, s_raw, q_raw = sums(len_raw, has_raw)
    n_clean, s_clean, q_clean = sums(len_clean, has_clean)
    n_both, s_raw_both, q_raw_both = sums(len_raw, both)
    _, s_clean_both, q_clean_both = sums(len_clean, both)
    bp, bb = np.nonzero((n_raw > 0) | (n_clean > 0))
    columns = {
        "n_raw": n_raw, "sum_raw": s_raw, "sumsq_raw": q_raw,
        "n_clean": n_clean, "sum_clean": s_clean, "sumsq_clean": q_clean,
        "n_both": n_both, "sum_raw_both": s_raw_both, "sumsq_raw_both": q_raw_both,
        "sum_clean_both": s_clean_both, "sumsq_clean_both": q_clean_both,
    }  # fmt: skip
    bone_cv = pl.DataFrame(
        [
            pl.Series("match_id", np.full(bp.size, sf.match_id, dtype=np.int32)),
            pl.Series("sequence_id", np.full(bp.size, sf.sequence_id, dtype=np.int32)),
            pl.Series("player_id", sf.player_ids[bp]),
            pl.Series("bone", bb.astype(np.int8)),
            *(pl.Series(name, values[bp, bb]) for name, values in columns.items()),
        ]
    )
    return CleanResult(
        rows=rows,
        coverage=coverage,
        bone_cv=bone_cv,
        raw=sf.pose if keep_intermediate else None,
        clean=clean if keep_intermediate else None,
    )
