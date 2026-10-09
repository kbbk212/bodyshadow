"""Phase 5a component figure: aim prior, keeper coverage and base(ball) -> docs/figures.

    uv run python -m scripts.value_components --config configs/paths.yaml

A sanity check for the reader: the three assumptions of `V` drawn from their config values, on a
105 m pitch (`pitch.length_m`). Needs no data. Writes `docs/figures/phase5_components.png`.
"""

from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import typer  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from bodyshadow.config import load_config  # noqa: E402
from bodyshadow.geometry.frames import GoalFrame  # noqa: E402
from bodyshadow.geometry.goal import goal_grid, solid_angle_weights  # noqa: E402
from bodyshadow.value.aim import aim_prior, placement  # noqa: E402
from bodyshadow.value.keeper import keeper_coverage  # noqa: E402
from bodyshadow.value.shot_value import location_base  # noqa: E402

app = typer.Typer(add_completion=False)
OUT = Path("docs/figures/phase5_components.png")

# --- reference palette (dataviz skill, light mode); sequential = the blue ramp, 100 -> 700
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE_RAMP = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)

# illustrative scenes (not data): a central and a wide ball, and a keeper 2 m off the line
CENTRAL_BALL_OUT_M = 16.0
WIDE_BALL = (11.0, 14.0)  # metres out from the goal line, metres to the side
KEEPER = (2.0, 1.2)  # metres out, metres to the ball's side


def goal_panel(ax, grid, values, title: str, note: str) -> None:
    img = values.reshape(grid.nz, grid.nx)
    w, h = float(np.linalg.norm(grid.corners[1] - grid.corners[0])), float(grid.corners[3][2])
    ax.imshow(img, origin="lower", cmap=SEQ, extent=(-w / 2, w / 2, 0, h), aspect="equal",
              vmin=0, interpolation="nearest")  # fmt: skip
    ax.plot([-w / 2, -w / 2, w / 2, w / 2], [0, h, h, 0], color=INK, linewidth=2.5)
    ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
    ax.text(0, -0.55, note, ha="center", va="top", fontsize=8, color=INK_2)
    ax.set_xlim(-w / 2 - 0.3, w / 2 + 0.3)
    ax.set_ylim(-0.1, h + 0.2)
    ax.axis("off")


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    cfg = load_config(config)
    goal = GoalFrame.canonical(cfg)
    grid = goal_grid(goal, int(cfg.geometry.goal_grid.nx), int(cfg.geometry.goal_grid.nz))
    m = placement(grid, cfg.geometry.aim_prior)
    xg = float(goal.centre[0])

    def ball(out_m: float, side_m: float) -> np.ndarray:
        return np.array([xg - out_m, side_m, 0.11], dtype=np.float32)

    central, wide = ball(CENTRAL_BALL_OUT_M, 0.0), ball(*WIDE_BALL)
    q_c = aim_prior(m, solid_angle_weights(central, grid))
    q_w = aim_prior(m, solid_angle_weights(wide, grid))
    keeper = np.array([xg - KEEPER[0], KEEPER[1]])
    s = keeper_coverage(grid, central, keeper, cfg.value.keeper)

    fig = plt.figure(figsize=(12, 8.4), facecolor=SURFACE)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.25], hspace=0.55, wspace=0.08)
    out_c = f"ball {CENTRAL_BALL_OUT_M:.0f} m out"
    notes = [
        f"{out_c}, central: mass low and near the posts",
        f"ball {WIDE_BALL[0]:.0f} m out, {WIDE_BALL[1]:.0f} m to the left: "
        "the far post is a smaller target",
        f"keeper {KEEPER[0]:.0f} m off the line, {out_c}; peak {s.max():.2f}",
    ]
    titles = ["Aim prior, central ball", "Aim prior, wide ball", "Keeper coverage"]
    for row, (values, title, note) in enumerate(zip([q_c, q_w, s], titles, notes, strict=True)):
        goal_panel(fig.add_subplot(gs[row, 1]), grid, values, title, note)

    # base(ball) over the attacking third, on a 0.5 m grid
    ax = fig.add_subplot(gs[:, 0])
    max_d = float(cfg.value.max_shot_distance_m)
    xs = np.arange(xg - max_d - 1.0, xg + 0.01, 0.5)
    ys = np.arange(-30.0, 30.01, 0.5)
    base = np.array(
        [[location_base(np.array([x, y, 0.11]), goal, cfg.value) for x in xs] for y in ys]
    )
    levels = [0.02, 0.05, 0.10, 0.20]
    ax.contourf(xs, ys, base, levels=[0.0, *levels, 1.0], cmap=SEQ)
    lines = ax.contour(xs, ys, base, levels=levels, colors=SURFACE, linewidths=1.2)
    label_y = -10.0  # labels sit on one line below the centre, away from the markers
    spots = []
    for lv in levels:
        row = base[np.argmin(np.abs(ys - label_y))]
        spots.append((float(xs[np.argmin(np.abs(row - lv))]), label_y))
    ax.clabel(lines, fmt=lambda v: f"{v:.2f}", fontsize=8, colors=INK, manual=spots)
    ax.plot([xg - 16.5, xg - 16.5, xg], [-20.16, 20.16, 20.16], color=MUTED, linewidth=1)
    ax.plot([xg - 16.5, xg], [-20.16, -20.16], color=MUTED, linewidth=1)
    ax.plot([xg, xg], [-goal.width / 2, goal.width / 2], color=INK, linewidth=4,
            solid_capstyle="butt")  # fmt: skip
    for x, label in [(xg - 11, "penalty spot"), (xg - 30, "30 m out")]:
        b = location_base(np.array([x, 0.0, 0.11]), goal, cfg.value)
        ax.plot(x, 0, "o", color=INK, markersize=5)
        ax.annotate(f"{label}: {b:.2f}", (x, 0), (0, 8), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)  # fmt: skip
    ax.set_aspect("equal")
    ax.set_xlim(xs[0], xg + 1.0)
    ax.set_ylim(ys[0], ys[-1])
    ax.set_title("Location term base(ball)", loc="left", fontsize=10, color=INK, fontweight="bold")
    ax.text(0.0, -0.09, f"chance from here before bodies and keeper; assumed, not fitted.\n"
            f"0 beyond {max_d:.0f} m - those frames are skipped.", transform=ax.transAxes,
            fontsize=8, color=INK_2, va="top")  # fmt: skip
    ax.set_xlabel("x (m), attacking right", color=INK_2, fontsize=9)
    ax.set_ylabel("y (m)", color=INK_2, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)

    title = "The three assumptions inside the shot-value function V (goal panels: shooter's view)"
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=int(cfg.figures.dpi), bbox_inches="tight", facecolor=SURFACE)
    typer.echo(f"wrote {OUT}")


if __name__ == "__main__":
    app()
