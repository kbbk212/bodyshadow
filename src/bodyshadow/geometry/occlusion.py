"""Occlusion Omega: the share of the goal's solid angle a body blocks, seen from the ball (3c).

One frame is one pass over all defenders: every ray starts at the ball, so the grid, the weights
and the two culls are computed once and shared. Per-defender Omega is a segmented reduction over
`CapsuleSet.owner`, and the team's union Omega comes for free from the same hit matrix.

Three values that are deliberately different:

- `omega`        solid-angle weighted, the headline number;
- `omega_uniform` the unweighted cell fraction, kept only to quantify the weighting bias;
- `omega_team`   the union over defenders — bodies overlap, so it is not the sum.

Missing bodies are **NaN, not zero**: a defender we could not see is not a defender who blocks
nothing. Culled defenders, in contrast, are exactly zero — the cull is a proof of no intersection.
"""

from dataclasses import dataclass

import numpy as np

from bodyshadow.config import Config
from bodyshadow.geometry.capsules import CapsuleSet
from bodyshadow.geometry.goal import GoalGrid, solid_angle_weights
from bodyshadow.geometry.raycast import capsule_cell_ranges, cone_cull, ray_hits_pairs


@dataclass(frozen=True)
class OcclusionResult:
    omega: np.ndarray  # (D,) float32, NaN = unusable body or ball inside it
    omega_uniform: np.ndarray  # (D,) float32
    blocked_sr: np.ndarray  # (D,) float32 steradians
    goal_sr: float  # sum of the cell weights: the goal's solid angle from the ball
    omega_team: float  # union over defenders, weighted
    ball_inside: np.ndarray  # (D,) bool
    culled: np.ndarray  # (D,) bool — proved to block nothing, no ray tested
    hits: np.ndarray | None = None  # (R, D) bool, only with keep_hits


def _rays(ball: np.ndarray, grid: GoalGrid) -> tuple[np.ndarray, np.ndarray]:
    v = grid.centres - np.asarray(ball, dtype=np.float32).reshape(3)
    L = np.linalg.norm(v, axis=1).astype(np.float32)
    return (v / L[:, None]).astype(np.float32), L


def _pairs(ranges: np.ndarray, nx: int) -> tuple[np.ndarray, np.ndarray]:
    """Explode inclusive `(ix0, ix1, iz0, iz1)` ranges to `(ray_idx, cap_idx)`, without a loop."""
    wide = np.maximum(ranges[:, 1] - ranges[:, 0] + 1, 0)
    tall = np.maximum(ranges[:, 3] - ranges[:, 2] + 1, 0)
    counts = (wide * tall).astype(np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    cap_idx = np.repeat(np.arange(ranges.shape[0], dtype=np.int64), counts)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    k = np.arange(total, dtype=np.int64) - np.repeat(starts, counts)
    w = np.repeat(wide.astype(np.int64), counts)
    ix = np.repeat(ranges[:, 0].astype(np.int64), counts) + k % w
    iz = np.repeat(ranges[:, 2].astype(np.int64), counts) + k // w
    return iz * nx + ix, cap_idx


def _ball_inside(ball: np.ndarray, caps: CapsuleSet) -> np.ndarray:
    """`(D,)` bool: is the ball inside any of this defender's capsules? (A tackle or a block.)"""
    inside = np.zeros(caps.n_owners, dtype=bool)
    if caps.owner.size == 0:
        return inside
    o = np.asarray(ball, dtype=np.float32).reshape(3)
    a, e = caps.a - o, caps.b - caps.a
    ee = np.einsum("nk,nk->n", e, e)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.clip(-np.einsum("nk,nk->n", a, e) / np.where(ee > 0, ee, np.nan), 0.0, 1.0)
    closest = a + np.nan_to_num(t)[:, None] * e
    hit = np.einsum("nk,nk->n", closest, closest) < caps.r * caps.r
    np.logical_or.at(inside, caps.owner, hit)
    return inside


def occlusion_frame(
    ball: np.ndarray,
    caps: CapsuleSet,
    grid: GoalGrid,
    cfg: Config,
    keep_hits: bool = False,
) -> OcclusionResult:
    """Omega for every defender of one frame, from one ball position."""
    ball = np.asarray(ball, dtype=np.float32).reshape(3)
    w = solid_angle_weights(ball, grid)
    goal_sr = float(np.nansum(w))
    D = caps.n_owners

    blocked = np.zeros(D, dtype=np.float32)
    cells = np.zeros(D, dtype=np.float32)
    union = np.zeros(grid.n_cells, dtype=bool)  # cells blocked by anybody: the team's Omega
    hits = np.zeros((grid.n_cells, D), dtype=bool) if keep_hits else None
    keep = np.zeros(D, dtype=bool)

    if caps.owner.size:
        centres, radii = caps.bounds()
        keep = cone_cull(ball, grid.corners, centres, radii)
        owners = np.flatnonzero(keep)
        if owners.size:
            sub = caps.subset(owners)
            d, L = _rays(ball, grid)
            ray_idx, cap_idx = _pairs(capsule_cell_ranges(ball, sub, grid), grid.nx)
            if ray_idx.size:
                hit = ray_hits_pairs(ball, d, L, sub, ray_idx, cap_idx)
                # one (cell, defender) may be hit by several capsules: deduplicate before weighting
                flat = ray_idx[hit] * owners.size + sub.owner[cap_idx[hit]]
                seen = np.zeros(grid.n_cells * owners.size, dtype=bool)
                seen[flat] = True
                cell, local = np.nonzero(seen.reshape(grid.n_cells, owners.size))
                np.add.at(blocked, owners[local], w[cell])
                np.add.at(cells, owners[local], 1.0)
                union[cell] = True
                if hits is not None:
                    hits[cell, owners[local]] = True

    with np.errstate(invalid="ignore"):
        # clipped because a body covering every cell sums the weights in a different order than
        # `goal_sr` does, and float32 can land a few ulps above 1
        omega = np.clip(blocked / np.float32(goal_sr), 0.0, 1.0).astype(np.float32)
    omega_uniform = (cells / np.float32(grid.n_cells)).astype(np.float32)
    team = float(np.nansum(w * union) / goal_sr) if goal_sr > 0 else float("nan")

    ball_inside = _ball_inside(ball, caps)
    bad = ~caps.usable
    if bool(cfg.geometry.exclude_ball_inside_body):
        bad = bad | ball_inside
    omega = np.where(bad, np.nan, omega).astype(np.float32)
    omega_uniform = np.where(bad, np.nan, omega_uniform).astype(np.float32)
    blocked_sr = np.where(bad, np.nan, blocked).astype(np.float32)

    return OcclusionResult(
        omega=omega,
        omega_uniform=omega_uniform,
        blocked_sr=blocked_sr,
        goal_sr=goal_sr,
        omega_team=team,
        ball_inside=ball_inside,
        culled=~keep,
        hits=hits,
    )


def occlusion(defender: CapsuleSet, ball: np.ndarray, grid: GoalGrid, cfg: Config) -> float:
    """`occlusion(defender, frame) -> Omega` — the one-defender convenience wrapper."""
    if defender.n_owners != 1:
        raise ValueError(f"occlusion() takes one defender, got {defender.n_owners}")
    return float(occlusion_frame(ball, defender, grid, cfg).omega[0])
