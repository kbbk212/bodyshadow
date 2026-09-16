"""The ray-capsule case figure for `docs/geometry_notes.md` (phase 3b).

Each panel is a plan view of one row of the case table: the bounded ray from the ball to a goal
cell, one capsule, and the closest pair of points the kernel finds.

    uv run python -m scripts.geometry_cases --config configs/paths.yaml
"""

from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import typer  # noqa: E402

from bodyshadow.config import load_config  # noqa: E402
from bodyshadow.geometry.capsules import CapsuleSet  # noqa: E402
from bodyshadow.geometry.raycast import segment_segment_dist2  # noqa: E402

# reference palette (dataviz skill, light mode), as in scripts/pose_report.py
SURFACE, INK, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#898781", "#c3c2b7"
HIT, MISS, RAY = "#2a78d6", "#eb6834", "#52514e"

BALL = (0.0, 0.0)
GOAL_X = 8.0
R = 0.25

# (title, bone a, bone b, radius, note) in the plan view (x forward to the goal, y lateral)
CASES = [
    ("bone across the ray, 0.20 m off", (4.0, 0.2), (4.0, 1.2), R, "distance to the bone < r"),
    ("the same bone, 0.45 m off", (4.0, 0.45), (4.0, 1.45), R, "distance to the bone > r"),
    ("past the end: the cap", (3.5, 1.1), (4.2, 0.2), R, "closest point is the endpoint"),
    ("parallel to the ray", (2.0, 0.2), (6.0, 0.2), R, "every s gives the same distance"),
    ("zero-length bone: a sphere", (4.0, 0.2), (4.0, 0.2), R, "C = 0 branch, t = 0"),
    ("ball inside the body", (0.0, 0.1), (0.6, 0.1), R, "contact frame: a hit, flagged by 3c"),
    ("behind the goal line", (9.0, 0.0), (9.6, 0.0), R, "the ray stops at the goal"),
    ("behind the ball", (-1.6, 0.0), (-1.0, 0.0), R, "s clamps to 0"),
]


def _caps(a: tuple[float, float], b: tuple[float, float], r: float) -> CapsuleSet:
    to3 = lambda p: np.array([p[0], p[1], 0.0], dtype=np.float32)  # noqa: E731
    return CapsuleSet(
        a=to3(a)[None],
        b=to3(b)[None],
        r=np.float32([r]),
        owner=np.zeros(1, np.int32),
        seg=np.zeros(1, np.int8),
        n_owners=1,
        usable=np.ones(1, bool),
    )


def _pill(a: tuple[float, float], b: tuple[float, float], r: float) -> list:
    """The capsule in data units: a disc at each endpoint plus the band between them."""
    patches = [plt.Circle(a, r), plt.Circle(b, r)]
    v = np.array([b[0] - a[0], b[1] - a[1]])
    n = np.linalg.norm(v)
    if n > 1e-9:
        p = np.array([-v[1], v[0]]) / n * r
        a2, b2 = np.array(a), np.array(b)
        patches.append(plt.Polygon([a2 + p, b2 + p, b2 - p, a2 - p]))
    return patches


def _panel(ax, title, a, b, r, note) -> None:
    caps = _caps(a, b, r)
    target = np.array([GOAL_X, 0.0, 0.0], dtype=np.float32)
    o = np.array([BALL[0], BALL[1], 0.0], dtype=np.float32)
    v = target - o
    L = float(np.linalg.norm(v))
    d = (v / L).astype(np.float32)
    d2 = float(segment_segment_dist2(o, d[None], np.float32([L]), caps.a, caps.b - caps.a)[0, 0])
    hit = d2 < r * r
    colour = HIT if hit else MISS

    ax.plot([o[0], target[0]], [o[1], target[1]], color=RAY, lw=1.2, zorder=2)
    for patch in _pill(a, b, r):  # in data units, so the radius is to scale
        patch.set(facecolor=colour, edgecolor="none", alpha=0.45, zorder=1)
        ax.add_patch(patch)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=1.4, zorder=3)
    ax.scatter([o[0]], [o[1]], s=26, color=INK, zorder=4)
    ax.plot([GOAL_X, GOAL_X], [-1.2, 1.2], color=AXIS, lw=3, zorder=1)
    ax.set_title(f"{title}: {'HIT' if hit else 'miss'}", fontsize=9, color=INK, loc="left")
    ax.text(0.02, 0.04, note, transform=ax.transAxes, fontsize=7.5, color=MUTED)
    ax.set_xlim(-2.4, 10.4)
    ax.set_ylim(-1.6, 3.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)


app = typer.Typer(add_completion=False)


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    cfg = load_config(config)
    plt.rcParams.update(
        {"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
         "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "axes.grid": False}
    )  # fmt: skip
    fig, axes = plt.subplots(4, 2, figsize=(9, 7), dpi=int(cfg.figures.dpi))
    for ax, case in zip(axes.ravel(), CASES, strict=True):
        _panel(ax, *case)
    fig.suptitle(
        "Ray-capsule cases: ball (dot) to goal cell, one capsule per panel",
        fontsize=10, color=INK, x=0.02, ha="left",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path("docs/figures/phase3b_cases.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    typer.echo(f"wrote {out}")


if __name__ == "__main__":
    app()
