"""Step 3 — left/right limb-swap repair.

For each limb chain (arm: shoulder–elbow–wrist; leg: hip–knee–ankle–heel–toes) and each frame `t`,
compare the frame with the *repaired* previous frame:

    c_keep = Σ‖L_t − L_{t−1}‖ + Σ‖R_t − R_{t−1}‖        c_swap = Σ‖R_t − L_{t−1}‖ + Σ‖L_t − R_{t−1}‖

and swap the chain's left and right joints at `t` iff `c_swap < swap_cost_margin · c_keep`. Only
joints present in both frames count, and at least `swap_min_joints` must be. When the comparison
is impossible (a gap), the chain restarts unswapped.

Because the repaired previous frame is either the raw previous frame or its swap, the rule can be
evaluated from the raw costs with one flip bit per player: if `t−1` was swapped, `c_keep` and
`c_swap` exchange roles. That keeps the loop to one pass over frames, vectorised over players.

A plausible "first frame of a run" cue from the hip vector was not implemented: facing derived from
the hips flips with the hips themselves, so it cannot tell a swap from a turn (and swaps are rare —
0.08 % of chain comparisons in the Phase 2 probe).
"""

import numpy as np

ARM = ("Shoulder", "Elbow", "Wrist")
LEG = ("Hip", "Knee", "Ankle", "Heel", "BigToe", "SmallToe")


def limb_chains(kp_index: dict[str, int]) -> list[tuple[list[int], list[int]]]:
    """(left ids, right ids) per chain, keeping only joints present on both sides."""
    chains = []
    for chain in (ARM, LEG):
        pairs = [
            (kp_index["l" + j], kp_index["r" + j])
            for j in chain
            if "l" + j in kp_index and "r" + j in kp_index
        ]
        if pairs:
            chains.append(([left for left, _ in pairs], [right for _, right in pairs]))
    return chains


def _cost(now: np.ndarray, prev: np.ndarray, min_joints: int) -> np.ndarray:
    """Summed joint distance `(F−1, P)` between chains `(F−1, P, J, 3)`; NaN if too few joints."""
    d = np.linalg.norm(now - prev, axis=-1)
    enough = (~np.isnan(d)).sum(axis=-1) >= min_joints
    return np.where(enough, np.nansum(d, axis=-1), np.nan)


def repair_limb_swaps(
    pose: np.ndarray, kp_index: dict[str, int], margin: float, min_joints: int
) -> tuple[np.ndarray, np.ndarray]:
    """Repaired pose (a copy) and `swapped (F, P)`: any chain of that player-frame was swapped."""
    F, P = pose.shape[:2]
    out = pose.copy()
    swapped = np.zeros((F, P), dtype=bool)
    if F < 2:
        return out, swapped
    for left, right in limb_chains(kp_index):
        L, R = pose[:, :, left], pose[:, :, right]
        keep = _cost(L[1:], L[:-1], min_joints) + _cost(R[1:], R[:-1], min_joints)
        cross = _cost(R[1:], L[:-1], min_joints) + _cost(L[1:], R[:-1], min_joints)
        valid = np.isfinite(keep) & np.isfinite(cross)
        swap_if_prev_raw = valid & (cross < margin * keep)
        swap_if_prev_swapped = valid & (keep < margin * cross)
        chain_swapped = np.zeros((F, P), dtype=bool)
        flip = np.zeros(P, dtype=bool)
        for t in range(1, F):
            flip = np.where(flip, swap_if_prev_swapped[t - 1], swap_if_prev_raw[t - 1])
            chain_swapped[t] = flip
        mask = chain_swapped[:, :, None, None]
        out[:, :, left] = np.where(mask, R, L)
        out[:, :, right] = np.where(mask, L, R)
        swapped |= chain_swapped
    return out, swapped
