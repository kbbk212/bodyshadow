"""The goal as an explicit rigid frame (phase 3c), plus random rigid transforms for tests.

Carrying the goal as a frame — centre, normal, up — rather than hard-coding `x = +L/2` is what
makes the rotation-invariance acceptance test possible: the whole scene (ball, body, goal) can be
moved by one transform and every derived quantity must be unchanged.

Canonical frame (02 §5.4, after normalisation): the defended goal is at `x = +L/2` with the pitch
at lower `x`, so the normal points *into* the pitch, `(-1, 0, 0)`, and up is `(0, 0, 1)`. The pitch
length varies by match (104/105/106 m), so it comes from `match_meta`, not from `pitch.yaml`.
"""

from dataclasses import dataclass

import numpy as np

from bodyshadow.config import Config
from bodyshadow.geometry.vec import cross3


@dataclass(frozen=True)
class GoalFrame:
    centre: np.ndarray  # (3,) float32 — centre of the goal mouth
    normal: np.ndarray  # (3,) float32 — unit, pointing into the pitch (toward the ball)
    up: np.ndarray  # (3,) float32 — unit, along the posts
    width: float
    height: float

    @classmethod
    def canonical(cls, cfg: Config, pitch_length_m: float | None = None) -> "GoalFrame":
        """The defended goal after normalisation; `pitch_length_m` overrides the config default."""
        length = float(cfg.pitch.length_m if pitch_length_m is None else pitch_length_m)
        height = float(cfg.pitch.goal_height_m)
        return cls(
            centre=np.array([0.5 * length, 0.0, 0.5 * height], dtype=np.float32),
            normal=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            up=np.array([0.0, 0.0, 1.0], dtype=np.float32),
            width=float(cfg.pitch.goal_width_m),
            height=height,
        )

    @property
    def across(self) -> np.ndarray:
        """Unit vector along the goal line, completing a right-handed `(across, up, normal)`."""
        return cross3(self.up, self.normal).astype(np.float32)

    def transform(self, R: np.ndarray, t: np.ndarray) -> "GoalFrame":
        R = np.asarray(R, dtype=np.float32)
        t = np.asarray(t, dtype=np.float32).reshape(3)
        return GoalFrame(
            centre=(R @ self.centre + t).astype(np.float32),
            normal=(R @ self.normal).astype(np.float32),
            up=(R @ self.up).astype(np.float32),
            width=self.width,
            height=self.height,
        )


def random_rigid(rng: np.random.Generator, translation_m: float = 20.0):
    """A random rotation matrix and translation, for the invariance tests."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R = (q * np.sign(np.linalg.det(q))).astype(np.float32)
    t = rng.uniform(-translation_m, translation_m, 3).astype(np.float32)
    return R, t
