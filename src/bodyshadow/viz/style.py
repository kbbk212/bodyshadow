"""Shared figure style (phase 9): accent for pass, neutral grey for fail, hollow for "can't tell".

Colours checked with the dataviz palette validator (light surface): accent vs fail grey dE 27.6
(normal vision), 24.6 (protan). The fail grey and the lightest ramp step sit below 3:1 contrast on
white, so every mark also has its own shape and the figures carry a legend or direct labels.
"""

from matplotlib.axes import Axes

INK, MUTED, ACCENT, GRID = "#1d2823", "#6b7a72", "#1f6a4c", "#d5dcd7"
FAIL = "#a3aca7"
RAMP = ("#6aae8e", "#2e7d5b", "#134a35")  # sequential, light -> dark; dE >= 16.3 between neighbours


def tidy(ax: Axes, grid_axis: str = "both") -> None:
    """Recessive grid, no top/right spines, ink-coloured ticks."""
    if grid_axis:
        ax.grid(color=GRID, lw=0.6, axis=grid_axis)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
