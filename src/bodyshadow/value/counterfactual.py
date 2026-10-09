"""Per-frame counterfactual: measured body vs canonical body at the same position (phase 5b).

For one shooting-zone frame, every usable defender `d` gets

    dV_d = V_cf,d - V_meas

where `V_meas` is the scene as measured and `V_cf,d` is the same scene with only `d` swapped for a
canonical body standing at `d`'s tracked position (`value/canonical.py`). Positive `dV` means the
measured body lowers the modelled threat more than the canonical one would.

`dV_d` is a **marginal** contribution given the teammates: a cell another defender already blocks
is blocked in both scenes, so `d`'s body adds nothing there. That is the right quantity for "what
did this body add", and it is why the blocked set is a union (`h = c > 0` over per-cell counts `c`)
rather than a sum of individual Omegas.

The scene: usable defenders as measured; every other outfield defender on the pitch (no pose, or
pose not usable) as a canonical body at their tracked position — the point-player assumption,
since nothing better is known. The keeper is a point (`value/keeper.py`), never a body.

One ray pass per frame: measured, filler, canonical and size-matched canonical bodies all go into
one `occlusion_frame` call with `keep_hits`, and the counterfactual is algebra on its hit matrix.
"""

from dataclasses import dataclass

import numpy as np

from bodyshadow.config import Config
from bodyshadow.geometry.capsules import capsules_from_keypoints
from bodyshadow.geometry.frames import GoalFrame
from bodyshadow.geometry.goal import GoalGrid, solid_angle_weights
from bodyshadow.geometry.occlusion import occlusion_frame
from bodyshadow.value.aim import aim_prior
from bodyshadow.value.canonical import canonical_facing, canonical_keypoints
from bodyshadow.value.keeper import keeper_coverage
from bodyshadow.value.shot_value import location_base


@dataclass(frozen=True)
class FrameCF:
    """One frame's result for `D` usable defenders. Deltas are NaN for contact frames."""

    base: float
    V_meas: float
    V_cf: np.ndarray  # (D,) fixed canonical
    dV: np.ndarray  # (D,)
    dV_size: np.ndarray  # (D,) dV(fixed) - dV(size-matched)
    dV_posture: np.ndarray  # (D,) dV(size-matched)
    dOmega_q: np.ndarray  # (D,) sum q (h - h^(d)): the aim-weighted twin of dV
    dOmega_sr: np.ndarray  # (D,) Omega_d(measured) - Omega_d(canonical), steradians, teammate-free
    culled: np.ndarray  # (D,) bool: neither body can block anything
    contact: np.ndarray  # (D,) bool: ball inside the measured or the canonical body
    keeper_found: bool
    # the hit masks behind it, for the sweep (`value/hits_store.py`)
    H: np.ndarray  # (R, D) bool measured
    G: np.ndarray  # (R, D) bool fixed canonical
    Gs: np.ndarray  # (R, D) bool size-matched canonical
    c: np.ndarray  # (R,) uint8 per-cell count of scene bodies blocking it


def scene_values(
    q: np.ndarray, s: np.ndarray, base: float, c: np.ndarray, H: np.ndarray, G: np.ndarray
) -> tuple[float, np.ndarray]:
    """`(V_meas, V_cf (D,))` from the hit matrices: the formula of `shot_value`, vectorised over d.

    `h^(d) = (c - H_d > 0) | G_d`: everyone else as in the scene, `d` replaced by `G_d`.
    """
    open_w = np.asarray(q, np.float64) * (1.0 - np.asarray(s, np.float64))  # (R,)
    v_meas = base * float(open_w[c == 0].sum())
    others = (c.astype(np.int16)[:, None] - H.astype(np.int16)) > 0
    blocked_cf = others | G
    v_cf = base * (open_w @ ~blocked_cf)
    return v_meas, v_cf


def counterfactual_frame(
    ball: np.ndarray,
    kp: np.ndarray,
    names: tuple[str, ...],
    xy: np.ndarray,
    scale: np.ndarray,
    heights: np.ndarray,
    filler_xy: np.ndarray,
    keeper_xy: np.ndarray | None,
    goal: GoalFrame,
    grid: GoalGrid,
    m: np.ndarray,
    cfg: Config,
    base: float | None = None,
) -> FrameCF | None:
    """The counterfactual for `D` usable defenders of one frame; `None` outside the shooting zone.

    `kp (D, K, 3)` measured keypoints, `xy (D, 2)` their tracked ground positions, `scale (D,)` the
    radius factor and `heights (D,)` the Phase 2 height (size-matched canonical); `filler_xy` the
    other outfield defenders on the pitch; `m` the aim placement (`aim.placement`, per grid).
    """
    ball = np.asarray(ball, dtype=np.float32).reshape(3)
    if base is None:
        base = location_base(ball, goal, cfg.value)
    if base <= 0:
        return None
    D, F = kp.shape[0], filler_xy.shape[0]
    stance = cfg.anthropometry.canonical_stance
    mode = str(stance.facing)

    face = canonical_facing(xy, ball, goal, mode) if D else np.zeros((0, 2), np.float32)
    fixed = canonical_keypoints(xy, face, names, stance) if D else kp[:0]
    sized = canonical_keypoints(xy, face, names, stance, heights) if D else kp[:0]
    if F:
        filler_face = canonical_facing(filler_xy, ball, goal, mode)
        fillers = canonical_keypoints(filler_xy, filler_face, names, stance)
    else:
        fillers = kp[:0]
    every = np.concatenate([kp, fillers, fixed, sized]).astype(np.float32)
    scales = np.concatenate([scale, np.ones(F, np.float32), np.ones(D, np.float32), scale]).astype(
        np.float32
    )
    caps, _ = capsules_from_keypoints(every, names, cfg, scale=scales)
    res = occlusion_frame(ball, caps, grid, cfg, keep_hits=True)
    hits, inside, culled = res.hits, res.ball_inside, res.culled

    meas, fill = np.arange(D), D + np.arange(F)
    cf, size = D + F + np.arange(D), 2 * D + F + np.arange(D)
    contact = inside[meas] | inside[cf] | inside[size]
    in_scene = np.concatenate([meas[~inside[meas]], fill[~inside[fill]]])
    c = hits[:, in_scene].sum(axis=1).astype(np.uint8)

    w = solid_angle_weights(ball, grid)
    q = aim_prior(m, w)
    s = keeper_coverage(grid, ball, keeper_xy, cfg.value.keeper)
    H = hits[:, meas] & ~inside[meas]  # a body holding the ball is not in the scene
    G, Gs = hits[:, cf], hits[:, size]
    v_meas, v_cf = scene_values(q, s, base, c, H, G)
    _, v_size = scene_values(q, s, base, c, H, Gs)

    dv = (v_cf - v_meas).astype(np.float32)
    dv_posture = (v_size - v_meas).astype(np.float32)
    qd = q.astype(np.float64)
    others = (c.astype(np.int16)[:, None] - H.astype(np.int16)) > 0
    d_omega_q = (float(qd[c > 0].sum()) - qd @ (others | G)).astype(np.float32)  # sum q (h - h^d)
    wd = np.nan_to_num(w.astype(np.float64))
    d_omega_sr = (wd @ H - wd @ G).astype(np.float32)

    nan = np.float32(np.nan)
    cull = culled[meas] & culled[cf] & culled[size]

    def delta(x: np.ndarray) -> np.ndarray:
        """Null on contact; exactly 0 when culled (the cull is a proof, not a rounding)."""
        return np.where(contact, nan, np.where(cull, np.float32(0), x)).astype(np.float32)

    return FrameCF(
        base=float(base),
        V_meas=float(v_meas),
        V_cf=np.where(contact, nan, v_cf.astype(np.float32)),
        dV=delta(dv),
        dV_size=delta(dv - dv_posture),
        dV_posture=delta(dv_posture),
        dOmega_q=delta(d_omega_q),
        dOmega_sr=delta(d_omega_sr),
        culled=cull,
        contact=contact,
        keeper_found=keeper_xy is not None and bool(np.isfinite(keeper_xy).all()),
        H=H,
        G=G,
        Gs=Gs,
        c=c,
    )
