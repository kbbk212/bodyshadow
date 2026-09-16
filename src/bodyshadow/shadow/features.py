"""Defender-per-pass body features and the wide modelling table (phase 4a).

Two feature sets over **the same passes, the same defenders, the same slots**:

- *baseline* — `perp_dist_m, along, margin_s, closing_mps` (lane geometry, tracking only) plus
  `gap_base = perp_dist - fixed_shadow_width_m / 2`: the point-player-with-a-fixed-shadow
  assumption every existing model makes;
- *body* — `width_union_m, cos_phi, sin_phi` from the measured pose, plus
  `gap_body = perp_dist - width_union / 2`.

Slots are chosen by `perp_dist` alone (`lane.select_slots`), so the only difference between the two
models is what each defender's blocking width is: a constant, or the body actually there.

Pose at the release instant is interpolated between the two bracketing 5 Hz `pose_clean` frames
(at most 0.2 s apart); if either is missing the body features are null and the pass falls out of
the comparison set, counted in the inclusion-bias table.
"""

import numpy as np
import polars as pl

from bodyshadow.config import Config
from bodyshadow.geometry.capsules import capsules_from_keypoints
from bodyshadow.geometry.width import projected_width
from bodyshadow.shadow.lane import Lane

UP = np.array([0.0, 0.0, 1.0], dtype=np.float32)
MAX_INTERP_GAP_FRAMES = 2  # 5 Hz frames: the two that bracket a release are 2 tracking frames apart


def interpolate_pose(before: np.ndarray, after: np.ndarray, weight: float) -> np.ndarray:
    """Linear blend of two keypoint arrays `(D, K, 3)`; a joint missing in either end stays NaN."""
    w = np.float32(np.clip(weight, 0.0, 1.0))
    return ((1.0 - w) * before + w * after).astype(np.float32)


def facing_vectors(kp: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """`(D, 2)` horizontal facing unit vectors from the hips, shoulders as fallback.

    `f = normalise(z_hat x (l_hip - r_hip))`: the direction the chest points, not where the player
    looks. NaN where neither pair is present.
    """
    idx = {n: i for i, n in enumerate(names)}
    hips = kp[:, idx["lHip"], :2] - kp[:, idx["rHip"], :2]
    shoulders = kp[:, idx["lShoulder"], :2] - kp[:, idx["rShoulder"], :2]
    v = np.where(np.isnan(hips).any(axis=1, keepdims=True), shoulders, hips)
    out = np.stack([v[:, 1], -v[:, 0]], axis=1)  # z_hat x v, in the plane
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (out / np.where(norm > 0, norm, np.nan)).astype(np.float32)


def body_features(
    lane: Lane,
    kp: np.ndarray,
    names: tuple[str, ...],
    player_ids: np.ndarray,
    side: np.ndarray,
    band: tuple[float, float],
    cfg: Config,
    scale: np.ndarray | None = None,
) -> pl.DataFrame:
    """Measured width across the lane and orientation relative to it, one row per defender.

    `phi` is the angle between the facing vector and the inward lane normal `-side·n`, so
    `cos_phi = 1` is a defender square to the lane and `cos_phi = 0` side-on. Angles are encoded as
    their cosine and sine — no raw angles reach a model.
    """
    caps, _ = capsules_from_keypoints(kp, names, cfg, scale=scale)
    full = projected_width(caps, lane.direction3)
    banded = projected_width(caps, lane.direction3, z_band=band)

    facing = facing_vectors(kp, names)
    inward = -np.asarray(side, dtype=np.float32)[:, None] * lane.n[None, :]
    cos_phi = np.einsum("dk,dk->d", facing, inward)
    cross = facing[:, 0] * inward[:, 1] - facing[:, 1] * inward[:, 0]
    return pl.DataFrame(
        {
            "player_id": pl.Series(np.asarray(player_ids, dtype=np.int32)),
            "width_union_m": pl.Series(banded.union_m).fill_nan(None),
            "width_extent_m": pl.Series(banded.extent_m).fill_nan(None),
            "width_full_m": pl.Series(full.union_m).fill_nan(None),
            "cos_phi": pl.Series(cos_phi.astype(np.float32)).fill_nan(None),
            "sin_phi": pl.Series(cross.astype(np.float32)).fill_nan(None),
            "body_usable": pl.Series(caps.usable),
        }
    )


def gaps(cfg: Config) -> list[pl.Expr]:
    """The two gap features: lane clearance under the fixed-shadow and the measured-body views."""
    half_fixed = float(cfg.passblock.fixed_shadow_width_m) / 2.0
    return [
        (pl.col("perp_dist_m") - half_fixed).cast(pl.Float32).alias("gap_base_m"),
        (pl.col("perp_dist_m") - pl.col("width_union_m") / 2.0)
        .cast(pl.Float32)
        .alias("gap_body_m"),
    ]


def slot_name(column: str, slot: int) -> str:
    """`perp_dist_m` in slot 0 -> `perp_dist_1`: the unit suffix drops, slots count from 1."""
    return f"{column.removesuffix('_m').removesuffix('_s')}_{slot + 1}"


SLOT_COLUMNS = (
    "perp_dist_m",
    "along",
    "margin_s",
    "closing_mps",
    "gap_base_m",
    "width_union_m",
    "cos_phi",
    "sin_phi",
    "gap_body_m",
    "body_usable",
    "padded",
)


def assemble_model_table(passes: pl.DataFrame, per_def: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Pivot the long per-defender table to one row per pass, with slot-suffixed columns.

    Two inclusion flags, because "all `k` defenders usable" is ambiguous when a pass has fewer than
    `k` lane defenders at all:

    - `body_ok` — every **real** slot has a usable body; a padded slot is nothing to measure, so it
      cannot disagree with the baseline. This is Phase 0 q10's convention and the phase 4 set.
    - `body_ok_strict` — `k` real slots, all usable. The stricter set, reported alongside.

    Passes that fail stay in the table: they are the comparison set's complement, and
    `docs/phase4_data.md` compares the two.
    """
    k = int(cfg.passblock.defenders_per_pass)
    wide = passes
    for slot in range(k):
        cols = per_def.filter(pl.col("slot") == slot).select(
            "match_id",
            "pass_id",
            *[pl.col(c).alias(slot_name(c, slot)) for c in SLOT_COLUMNS],
        )
        wide = wide.join(cols, on=["match_id", "pass_id"], how="left")

    usable = [pl.col(f"body_usable_{j + 1}").fill_null(False) for j in range(k)]
    padded = [pl.col(f"padded_{j + 1}").fill_null(True) for j in range(k)]
    return wide.with_columns(
        pl.all_horizontal([u | p for u, p in zip(usable, padded, strict=True)]).alias("body_ok"),
        pl.all_horizontal(usable).alias("body_ok_strict"),
        pl.sum_horizontal([c.cast(pl.Int8) for c in padded]).alias("n_padded"),
    )
