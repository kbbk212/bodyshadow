"""Keypoints -> capsules (phase 3a).

A body is a set of capsules (segment `a -> b` plus a radius), not a convex hull and not a dot.
Segments, seed radii, `radius_multiplier` and `torso_mode` come from `configs/anthropometry.yaml`;
nothing here defines geometry of its own.

Struct-of-arrays, not a list of `Capsule` objects: the ray kernel (3b) needs contiguous `(N, 3)`
arrays, and one frame is one kernel call over every defender.

Three points are virtual (`derive_keypoints`): `headCentre` (the provider has no head-top joint),
a `midHip` fallback and a `neck` fallback for the frames where the provider mid points are missing.

Usability follows Phase 2 (`pose.usable_segments` + `pose.core_joints`, see `pose/clean.py`): the
*geometric* half of that rule is checked here — the endpoints must be present. The bone-flag and
ground-offset halves live in `pose_clean` columns and are applied by the caller, because a capsule
set can also be built from synthetic or canonical keypoints that have no such columns.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.geometry.vec import cross3
from bodyshadow.pose.bones import bone_group

# The seed radii in anthropometry.yaml are round-number approximations of adult male segment
# half-widths, not fitted values; Phase 5b perturbs them through `radius_multiplier`.
HEAD_CENTRE_BEHIND_NOSE_M = 0.08  # head centre sits behind the nose along the facing direction
HEAD_CENTRE_ABOVE_NECK_M = 0.15  # last-resort head centre: up the torso axis from the neck
DUAL_TORSO_RADIUS_M = 0.10  # torso_mode: dual (3a section 9) — hip -> shoulder capsule per side
FALLBACK_HEIGHT_PAD_M = 0.08  # head top above the stacked bones, when height_est_m is null
FALLBACK_HEIGHT_BONES = ("shank", "thigh", "torso", "head")  # stacked for the height fallback
DERIVED_POINTS = ("headCentre", "midShoulder")
UP = np.array([0.0, 0.0, 1.0], dtype=np.float32)


@dataclass(frozen=True)
class CapsuleSet:
    """Capsules of one frame of defenders, flattened. `owner` indexes that defender list."""

    a: np.ndarray  # (N, 3) float32  segment start
    b: np.ndarray  # (N, 3) float32  segment end
    r: np.ndarray  # (N,)   float32  radius
    owner: np.ndarray  # (N,) int32  index into the defender list, [0, n_owners)
    seg: np.ndarray  # (N,)  int8    segment id (effective config order)
    n_owners: int
    usable: np.ndarray  # (D,) bool  geometric usability (see module docstring)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-owner bounding spheres `((D, 3), (D,))`: centroid of endpoints, max reach.

        Approximate (not the smallest enclosing sphere) but guaranteed to contain every point of
        every capsule surface, which is all the 3b cull needs. An owner with no capsule gets a NaN
        centre and radius 0, so every cull test against it is False.
        """
        centres = np.full((self.n_owners, 3), np.nan, dtype=np.float32)
        radii = np.zeros(self.n_owners, dtype=np.float32)
        if self.owner.size == 0:
            return centres, radii
        pts = np.concatenate([self.a, self.b])  # (2N, 3)
        own = np.concatenate([self.owner, self.owner])
        counts = np.bincount(own, minlength=self.n_owners).astype(np.float64)
        sums = np.stack(  # bincount, not np.add.at: the same reduction, an order faster
            [np.bincount(own, weights=pts[:, k], minlength=self.n_owners) for k in range(3)],
            axis=1,
        )
        has = counts > 0
        centres[has] = (sums[has] / counts[has, None]).astype(np.float32)
        reach = np.linalg.norm(pts - centres[own], axis=1) + np.concatenate([self.r, self.r])
        out = np.zeros(self.n_owners, dtype=np.float32)
        np.maximum.at(out, own, reach.astype(np.float32))
        radii[has] = out[has]
        return centres, radii

    def capsule_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-capsule bounding spheres `((N, 3), (N,))`: midpoint, half-length + radius."""
        centres = (0.5 * (self.a + self.b)).astype(np.float32)
        radii = (0.5 * np.linalg.norm(self.b - self.a, axis=1) + self.r).astype(np.float32)
        return centres, radii

    def subset(self, owners: np.ndarray) -> "CapsuleSet":
        """The capsules of `owners` (indices into `[0, n_owners)`), re-indexed from 0."""
        owners = np.asarray(owners, dtype=np.int32)
        remap = np.full(self.n_owners, -1, dtype=np.int32)
        remap[owners] = np.arange(owners.size, dtype=np.int32)
        keep = remap[self.owner] >= 0
        return CapsuleSet(
            a=self.a[keep],
            b=self.b[keep],
            r=self.r[keep],
            owner=remap[self.owner[keep]],
            seg=self.seg[keep],
            n_owners=int(owners.size),
            usable=self.usable[owners],
        )

    def transform(self, R: np.ndarray, t: np.ndarray) -> "CapsuleSet":
        """Rigidly move every capsule (`x -> R x + t`); radii are unchanged."""
        R = np.asarray(R, dtype=np.float32)
        t = np.asarray(t, dtype=np.float32).reshape(3)
        return CapsuleSet(
            a=(self.a @ R.T + t).astype(np.float32),
            b=(self.b @ R.T + t).astype(np.float32),
            r=self.r,
            owner=self.owner,
            seg=self.seg,
            n_owners=self.n_owners,
            usable=self.usable,
        )


@lru_cache(maxsize=16)
def segment_table(cfg: Config) -> tuple[tuple[str, str, str, float], ...]:
    """`(name, kp_a, kp_b, radius_m)` per effective capsule, in config order.

    `torso_mode: dual` replaces the single `neck -> midHip` torso with `l_torso` and `r_torso`
    (`hip -> shoulder`, a narrower radius); everything downstream is unchanged.
    """
    anthro = cfg.anthropometry
    if anthro.torso_mode not in ("single", "dual"):
        raise ValueError(f"anthropometry.torso_mode must be single|dual, got {anthro.torso_mode!r}")
    out: list[tuple[str, str, str, float]] = []
    for name, spec in anthro.segments.items():
        if name == "torso" and anthro.torso_mode == "dual":
            for side in ("l", "r"):
                out.append((f"{side}_torso", f"{side}Hip", f"{side}Shoulder", DUAL_TORSO_RADIUS_M))
            continue
        out.append((name, str(spec[0]), str(spec[1]), float(spec[2])))
    return tuple(out)


@lru_cache(maxsize=32)
def _endpoint_indices(
    names: tuple[str, ...], segments: tuple[tuple[str, str, str, float], ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached `(ia, ib, radii)` lookup for one keypoint layout and segment table."""
    index = {n: i for i, n in enumerate(names)}
    missing = sorted({j for _, ja, jb, _ in segments for j in (ja, jb) if j not in index})
    if missing:
        raise KeyError(f"keypoint layout is missing segment endpoints {missing}")
    ia = np.array([index[ja] for _, ja, _, _ in segments], dtype=np.int32)
    ib = np.array([index[jb] for _, _, jb, _ in segments], dtype=np.int32)
    radii = np.array([r for *_, r in segments], dtype=np.float32)
    return ia, ib, radii


def _normalise(v: np.ndarray) -> np.ndarray:
    """Unit vectors along the last axis; a zero-length vector becomes NaN, not a division error."""
    n = np.sqrt(np.einsum("...k,...k->...", v, v))[..., None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (v / np.where(n > 0, n, np.nan)).astype(np.float32)


def derive_keypoints(kp: np.ndarray, names: tuple[str, ...]) -> tuple[np.ndarray, tuple[str, ...]]:
    """Append `headCentre` and `midShoulder`, and fill a missing `midHip` / `neck`.

    `(..., K, 3) -> (..., K + 2, 3)`. `headCentre` is the ear midpoint; if an ear is missing it is
    the nose moved back along the facing direction (from the hip axis); if the nose or a hip is
    missing too it is the neck moved up the torso axis. A derived point is NaN when every fallback
    input is NaN — a missing point is never invented from nothing.
    """
    if kp.shape[-1] != 3 or kp.shape[-2] != len(names):
        raise ValueError(f"kp {kp.shape} does not match {len(names)} keypoint names")
    if any(p in names for p in DERIVED_POINTS):
        raise ValueError(f"keypoints already derived: {names}")
    flat = np.ascontiguousarray(kp, dtype=np.float32).reshape(-1, len(names), 3).copy()
    idx = {n: i for i, n in enumerate(names)}

    def pt(name: str) -> np.ndarray:
        return flat[:, idx[name]]

    mid_hip = 0.5 * (pt("lHip") + pt("rHip"))
    mid_shoulder = 0.5 * (pt("lShoulder") + pt("rShoulder"))
    flat[:, idx["midHip"]] = np.where(np.isnan(pt("midHip")), mid_hip, pt("midHip"))
    flat[:, idx["neck"]] = np.where(np.isnan(pt("neck")), mid_shoulder, pt("neck"))

    ears = 0.5 * (pt("lEar") + pt("rEar"))
    head = ears
    if np.isnan(ears).any():  # the fallbacks cost more than the ear midpoint: only when needed
        facing = _normalise(cross3(pt("lHip") - pt("rHip"), UP))
        from_nose = pt("nose") - HEAD_CENTRE_BEHIND_NOSE_M * facing
        from_neck = pt("neck") + HEAD_CENTRE_ABOVE_NECK_M * _normalise(pt("neck") - pt("midHip"))
        head = np.where(np.isnan(ears), np.where(np.isnan(from_nose), from_neck, from_nose), ears)

    out = np.concatenate([flat, head[:, None], mid_shoulder[:, None]], axis=1)
    return out.reshape(*kp.shape[:-2], len(names) + 2, 3), names + DERIVED_POINTS


@lru_cache(maxsize=16)
def _usable_cols(names: tuple[str, ...], cfg: Config) -> tuple[int, ...]:
    """Column indices the usability rule needs, resolved once per keypoint layout and config."""
    idx = {n: i for i, n in enumerate(names)}
    defined = dict(cfg.anthropometry.segments)
    unknown = [s for s in cfg.pose.usable_segments if s not in defined]
    if unknown:
        raise ValueError(f"pose.usable_segments not in anthropometry.segments: {unknown}")
    required = {str(defined[s][end]) for s in cfg.pose.usable_segments for end in (0, 1)}
    required |= set(cfg.pose.core_joints)
    return tuple(idx[n] for n in sorted(required) if n in idx)


def usable_mask(kp: np.ndarray, names: tuple[str, ...], cfg: Config) -> np.ndarray:
    """`(D,)` bool: are the endpoints of every `pose.usable_segments` segment present?

    The rule (torso and both thighs, plus `pose.core_joints`) is Phase 2's, read from the same
    config keys; this is its geometric half only — bone flags and ground offsets come from
    `pose_clean`. Joints the layout does not carry (Phase 1 drops eyes, thumbs, pinkies) are
    skipped rather than treated as missing.
    """
    return ~np.isnan(kp[:, list(_usable_cols(names, cfg))]).any(axis=(1, 2))


def capsules_from_keypoints(
    kp: np.ndarray,
    names: tuple[str, ...],
    cfg: Config,
    scale: np.ndarray | None = None,
) -> tuple[CapsuleSet, np.ndarray]:
    """One frame of keypoints `(D, K, 3)` -> `(CapsuleSet, missing (D, S) bool)`.

    Segments with a NaN endpoint are dropped (a body seen without a forearm is still a body);
    `missing` records which, for bookkeeping. `scale` is the per-defender radius factor from
    `radius_scale`; radii are `seed x radius_multiplier x scale`, while lengths are always the
    measured ones. Any keypoints work — measured, synthetic, or Phase 5a's canonical stance.
    """
    if kp.ndim != 3:
        raise ValueError(f"kp must be (D, K, 3), got {kp.shape}")
    if not any(p in names for p in DERIVED_POINTS):
        kp, names = derive_keypoints(kp, names)
    kp = np.ascontiguousarray(kp, dtype=np.float32)
    segments = segment_table(cfg)
    ia, ib, seed_r = _endpoint_indices(names, segments)
    n_def, n_seg = kp.shape[0], len(segments)

    a, b = kp[:, ia], kp[:, ib]  # (D, S, 3)
    missing = np.isnan(a).any(axis=-1) | np.isnan(b).any(axis=-1)
    radii = np.broadcast_to(seed_r, (n_def, n_seg)) * np.float32(
        cfg.anthropometry.radius_multiplier
    )
    if scale is not None:
        radii = radii * np.asarray(scale, dtype=np.float32).reshape(n_def, 1)

    d_idx, s_idx = np.nonzero(~missing)
    caps = CapsuleSet(
        a=np.ascontiguousarray(a[d_idx, s_idx]),
        b=np.ascontiguousarray(b[d_idx, s_idx]),
        r=np.ascontiguousarray(radii)[d_idx, s_idx].astype(np.float32),
        owner=d_idx.astype(np.int32),
        seg=s_idx.astype(np.int8),
        n_owners=n_def,
        usable=usable_mask(kp, names, cfg),
    )
    return caps, missing


def player_heights(bone_medians: pl.DataFrame, player_ids: np.ndarray, cfg: Config) -> np.ndarray:
    """Per-player height `(P,)` in metres from Phase 2: the pose estimate, else a bone stack.

    `height_est_m` is null for players with no usable upright frames; those fall back to stacked
    bone medians (shank + thigh + torso + head + a head-top pad), and players absent from the table
    to `reference_height_m`.
    """
    player_ids = np.asarray(player_ids, dtype=np.int64)
    heights: dict[int, float] = {}
    if bone_medians.height:
        est = bone_medians.group_by("player_id").agg(
            pl.col("height_est_m").drop_nulls().first().alias("h")
        )
        stacked = (
            bone_medians.with_columns(
                pl.col("bone")
                .cast(pl.String)
                .map_elements(bone_group, return_dtype=pl.String)
                .alias("group")
            )
            .filter(pl.col("group").is_in(list(FALLBACK_HEIGHT_BONES)))
            .group_by("player_id", "group")
            .agg(pl.col("median_m").mean().alias("m"))
            .group_by("player_id")
            .agg(pl.col("m").sum().alias("h"), pl.col("m").len().alias("n"))
            .filter(pl.col("n") == len(FALLBACK_HEIGHT_BONES))
        )
        fallback = dict(zip(stacked["player_id"], stacked["h"], strict=True))
        for pid, h in zip(est["player_id"], est["h"], strict=True):
            value = h if h is not None else fallback.get(pid)
            if value is not None:
                heights[int(pid)] = float(value) + (0.0 if h is not None else FALLBACK_HEIGHT_PAD_M)
    ref = float(cfg.anthropometry.reference_height_m)
    return np.array([heights.get(int(p), ref) for p in player_ids], dtype=np.float32)


def radius_scale(bone_medians: pl.DataFrame, player_ids: np.ndarray, cfg: Config) -> np.ndarray:
    """Per-player radius factor `(P,)`: `player_heights / reference_height_m`, clipped.

    Bone *lengths* are already per-player, so only radii are scaled.
    """
    anthro = cfg.anthropometry
    if not anthro.scale_radii_by_height:
        return np.ones(np.asarray(player_ids).size, dtype=np.float32)
    h = player_heights(bone_medians, player_ids, cfg)
    lo, hi = (float(v) for v in anthro.radius_scale_clip)
    return np.clip(h / np.float32(anthro.reference_height_m), lo, hi).astype(np.float32)
