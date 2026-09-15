"""A synthetic walking skeleton in the provider's joint layout, for the pose-cleaning unit tests."""

import numpy as np

from bodyshadow.io.joints import JOINTS

DROPPED = ("lEye", "rEye", "lThumb", "rThumb", "lPinky", "rPinky")
KP_NAMES: tuple[str, ...] = tuple(j for j in JOINTS if j not in DROPPED)
KPI = {n: i for i, n in enumerate(KP_NAMES)}
FPS = 25

# standing template: x forward, y left, z up (metres); right side mirrors y
_LEFT = {
    "Ear": (0.0, 0.08, 1.60), "Shoulder": (0.0, 0.20, 1.45), "Elbow": (0.0, 0.22, 1.15),
    "Wrist": (0.0, 0.22, 0.88), "Hip": (0.0, 0.12, 0.95), "Knee": (0.0, 0.12, 0.52),
    "Ankle": (0.0, 0.12, 0.10), "Heel": (-0.05, 0.12, 0.05), "BigToe": (0.15, 0.12, 0.03),
    "SmallToe": (0.13, 0.16, 0.03),
}  # fmt: skip
_MID = {"nose": (0.08, 0.0, 1.62), "neck": (0.0, 0.0, 1.50), "midHip": (0.0, 0.0, 0.95)}
_ARM_SWING = {"Elbow": 0.10, "Wrist": 0.15}
_LEG_SWING = {"Knee": 0.10, "Ankle": 0.25, "Heel": 0.25, "BigToe": 0.25, "SmallToe": 0.25}


def template() -> np.ndarray:
    out = np.zeros((len(KP_NAMES), 3), dtype=np.float32)
    for name, xyz in _MID.items():
        out[KPI[name]] = xyz
    for part, (x, y, z) in _LEFT.items():
        out[KPI["l" + part]] = (x, y, z)
        out[KPI["r" + part]] = (x, -y, z)
    return out


def walk(
    frames: int,
    players: int = 1,
    speed_mps: float = 1.5,
    stride_hz: float = 1.8,
    noise_m: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """`(F, P, K, 3)` float32: players walking toward +x with swinging arms and legs."""
    t = np.arange(frames, dtype=np.float32) / FPS
    phase = np.sin(2 * np.pi * stride_hz * t)
    base = template()
    pose = np.broadcast_to(base, (frames, players, *base.shape)).copy()
    pose[..., 0] += (speed_mps * t)[:, None, None]
    for part, amp in _ARM_SWING.items():
        pose[:, :, KPI["l" + part], 0] += (amp * phase)[:, None]
        pose[:, :, KPI["r" + part], 0] -= (amp * phase)[:, None]
    for part, amp in _LEG_SWING.items():
        pose[:, :, KPI["l" + part], 0] -= (amp * phase)[:, None]
        pose[:, :, KPI["r" + part], 0] += (amp * phase)[:, None]
    for p in range(players):
        pose[:, p, :, 1] += 3.0 * p
    if noise_m:
        pose += np.random.default_rng(seed).normal(0, noise_m, pose.shape).astype(np.float32)
    return pose
