"""Goal grid and solid-angle weights (phase 3c).

The goal mouth is split into `nx x nz` equal-area cells, row-major `(iz, ix)`, so cell `i` of a ray
array is `iz * nx + ix` — the indexing `raycast.capsule_cell_ranges` returns ranges in.

**Equal-area cells do not carry equal weight.** A patch `dA` at distance `r` whose normal makes an
angle `theta` with the line of sight subtends `dOmega = cos(theta) dA / r^2` steradians, so from an
off-centre ball the far-post cells are both farther (`1/r^2`) and more oblique (`cos theta`):

    v_i = c_i - o,   r_i = |v_i|,   cos theta_i = |v_i . n| / r_i,   w_i = cos theta_i dA / r_i^2

Unweighted occlusion overcounts those cells — that is design decision 3 of the high-level plan, and
the acceptance test quantifies the bias. `sum_i w_i` converges to the goal's exact solid angle
(`rectangle_solid_angle`) as the grid refines, which is how the weights are tested.
"""

from dataclasses import dataclass

import numpy as np

from bodyshadow.geometry.frames import GoalFrame


@dataclass(frozen=True)
class GoalGrid:
    centres: np.ndarray  # (R, 3) float32, row-major (iz, ix)
    ix: np.ndarray  # (R,) int16
    iz: np.ndarray  # (R,) int16
    nx: int
    nz: int
    cell_area: float
    corners: np.ndarray  # (4, 3) float32, cyclic from the (ix, iz) = (0, 0) end
    normal: np.ndarray  # (3,) float32, into the pitch

    @property
    def n_cells(self) -> int:
        return self.nx * self.nz


def goal_grid(goal: GoalFrame, nx: int, nz: int) -> GoalGrid:
    """Cell centres on the goal rectangle. `nx` across the mouth, `nz` up the posts."""
    nx, nz = int(nx), int(nz)
    if nx < 1 or nz < 1:
        raise ValueError(f"goal grid must be at least 1 x 1, got {nx} x {nz}")
    across, up = goal.across, goal.up
    c0 = goal.centre - 0.5 * goal.width * across - 0.5 * goal.height * up
    du, dv = goal.width / nx, goal.height / nz

    ix, iz = np.meshgrid(np.arange(nx), np.arange(nz), indexing="xy")
    ix, iz = ix.ravel(), iz.ravel()  # row-major (iz, ix): cell i = iz * nx + ix
    centres = (c0 + ((ix + 0.5) * du)[:, None] * across + ((iz + 0.5) * dv)[:, None] * up).astype(
        np.float32
    )
    corners = np.stack(
        [
            c0,
            c0 + goal.width * across,
            c0 + goal.width * across + goal.height * up,
            c0 + goal.height * up,
        ]
    ).astype(np.float32)
    return GoalGrid(
        centres=centres,
        ix=ix.astype(np.int16),
        iz=iz.astype(np.int16),
        nx=nx,
        nz=nz,
        cell_area=float(du * dv),
        corners=corners,
        normal=np.asarray(goal.normal, dtype=np.float32),
    )


def solid_angle_weights(o: np.ndarray, grid: GoalGrid) -> np.ndarray:
    """`(R,)` float32 steradians subtended by each cell, seen from `o`."""
    o = np.asarray(o, dtype=np.float32).reshape(3)
    v = grid.centres - o
    r2 = np.einsum("rk,rk->r", v, v, dtype=np.float32)
    r = np.sqrt(r2)
    cos_theta = np.abs(v @ grid.normal) / np.where(r > 0, r, np.nan)
    return (cos_theta * np.float32(grid.cell_area) / np.where(r2 > 0, r2, np.nan)).astype(
        np.float32
    )


def rectangle_solid_angle(o: np.ndarray, goal: GoalFrame) -> float:
    """Exact solid angle of the goal rectangle from `o` (float64, reference for tests).

    With the rectangle in its own coordinates relative to the foot of the perpendicular from `o`,
    at perpendicular distance `h`:
    `F(u, v) = atan(u v / (h sqrt(u^2 + v^2 + h^2)))`, and
    `Omega = F(u2, v2) - F(u1, v2) - F(u2, v1) + F(u1, v1)`.
    """
    o = np.asarray(o, dtype=np.float64).reshape(3)
    centre = np.asarray(goal.centre, dtype=np.float64)
    n = np.asarray(goal.normal, dtype=np.float64)
    across = np.asarray(goal.across, dtype=np.float64)
    up = np.asarray(goal.up, dtype=np.float64)

    rel = centre - o
    h = abs(rel @ n)
    if h <= 0:
        raise ValueError("the ball is in the goal plane: the solid angle is undefined")
    u0, v0 = rel @ across, rel @ up  # the centre, in plane coordinates from the perpendicular foot
    u1, u2 = u0 - 0.5 * goal.width, u0 + 0.5 * goal.width
    v1, v2 = v0 - 0.5 * goal.height, v0 + 0.5 * goal.height

    def F(u: float, v: float) -> float:
        return float(np.arctan2(u * v, h * np.sqrt(u * u + v * v + h * h)))

    return F(u2, v2) - F(u1, v2) - F(u2, v1) + F(u1, v1)
