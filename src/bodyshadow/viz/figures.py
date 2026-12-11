"""README figures (phase 9). Both build from committed files only: no real data needed.

Figure 1: the 16 studies against the kit's five checks (`docs/studies.yaml`).
Figure 2: how often the kit finds a planted skill, by matches per player (8a's curve).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from bodyshadow.viz.style import ACCENT, FAIL, INK, MUTED, RAMP, tidy  # noqa: E402

CHECKS = ("measurable", "stable", "beyond_position", "placebo", "outcome")
CHECK_LABELS = (
    "Measures\nwhat it says",
    "Same player,\nother matches",
    "Beyond position\nand team",
    "Beats a\nplacebo",
    "Linked to\nan outcome",
)
GROUPS = ("body", "actions", "back line")
GROUP_LABELS = {
    "body": "The defender's body",
    "actions": "Actions and decisions",
    "back line": "The back line",
}

# status -> (marker, face, edge, size, label). Shape carries the status; colour repeats it.
MARKS = {
    "pass": ("o", ACCENT, ACCENT, 110, "Passes"),
    "partial": ("o", "half", ACCENT, 110, "Partly"),
    "fail": ("X", FAIL, MUTED, 95, "Fails"),
    "underpowered": ("o", "white", MUTED, 95, "Too little data to tell"),
    "not_reached": ("_", MUTED, MUTED, 60, "Not tested (study stopped earlier or not part of it)"),
}
MARKS["not_tested"] = MARKS["not_reached"]
X0, DX = 5.4, 1.3  # first check column and spacing, in row-label units


def _px(width_px: int, dpi: int, aspect: float) -> tuple[float, float]:
    w = width_px / dpi
    return w, w * aspect


def figure1(studies: list[dict], path: Path, width_px: int = 1600, dpi: int = 200) -> Path:
    """One row per study, grouped by level; one column per check; status as a mark."""
    rows: list[dict | str] = []
    for g in GROUPS:
        members = [s for s in studies if s["group"] == g]
        if members:
            rows.append(g)
            rows.extend(members)
    fig, ax = plt.subplots(figsize=_px(width_px, dpi, 0.80), dpi=dpi)
    try:
        n = len(rows)
        for i, r in enumerate(rows):
            y = n - 1 - i
            if isinstance(r, str):
                ax.text(
                    -0.42,
                    y,
                    GROUP_LABELS[r],
                    ha="left",
                    va="center",
                    fontsize=9,
                    color=MUTED,
                    fontweight="bold",
                    transform=ax.transData,
                )
                continue
            ax.text(
                -0.42,
                y,
                f"{r['id']}  {r['title']}",
                ha="left",
                va="center",
                fontsize=8.5,
                color=INK,
            )
            for j, c in enumerate(CHECKS):
                marker, face, edge, size, _ = MARKS[r["checks"][c]]
                x = X0 + DX * j
                if face == "half":
                    ax.scatter(
                        x,
                        y,
                        s=size,
                        marker=marker,
                        facecolor="white",
                        edgecolor=edge,
                        linewidth=1.6,
                        zorder=3,
                    )
                    ax.scatter(
                        x,
                        y,
                        s=size,
                        marker=matplotlib.markers.MarkerStyle("o", fillstyle="left"),
                        color=edge,
                        linewidth=0,
                        zorder=4,
                    )
                elif marker == "_":
                    ax.scatter(x, y, s=size, marker=marker, color=face, linewidth=1.2, zorder=3)
                else:
                    lw = 1.6 if marker == "o" else 1.0
                    ax.scatter(
                        x,
                        y,
                        s=size,
                        marker=marker,
                        facecolor=face,
                        edgecolor=edge,
                        linewidth=lw,
                        zorder=3,
                    )
            if i < n - 1 and not isinstance(rows[i + 1], str):
                ax.axhline(y - 0.5, xmin=0.0, xmax=1.0, color="#eef1ef", lw=0.6, zorder=0)
        ax.set_xlim(-0.5, X0 + DX * (len(CHECKS) - 1) + 0.65)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_xticks(
            [X0 + DX * j for j in range(len(CHECKS))], CHECK_LABELS, fontsize=7.5, color=INK
        )
        ax.xaxis.set_ticks_position("top")
        ax.tick_params(length=0)
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        order = ("pass", "partial", "fail", "underpowered", "not_reached")
        handles = []
        for k in order:
            marker, face, edge, size, label = MARKS[k]
            fill = "left" if face == "half" else "full"
            handles.append(
                Line2D(
                    [],
                    [],
                    ls="",
                    marker=marker,
                    markersize=size**0.5 * 0.8,
                    fillstyle=fill,
                    markerfacecolor=edge if face == "half" else face,
                    markerfacecoloralt="white",
                    markeredgecolor=edge,
                    markeredgewidth=1.4 if marker == "o" else 1.0,
                    label=label,
                )
            )
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=3,
            frameon=False,
            fontsize=7.5,
            labelcolor=INK,
            handletextpad=0.3,
            columnspacing=1.2,
        )
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, facecolor="white")
    finally:
        plt.close(fig)
    return path


def figure2(
    curve: dict, path: Path, width_px: int = 1600, dpi: int = 200, median_matches: int = 2
) -> Path:
    """Chance the kit's stability check finds a planted skill, against matches per player."""
    fig, ax = plt.subplots(figsize=_px(width_px, dpi, 0.58), dpi=dpi)
    try:
        m = curve["matches"]
        ax.axhline(0.8, color=MUTED, lw=1, ls="--", zorder=1)
        ax.text(
            m[-1], 0.81, "80 %, the usual bar", color=MUTED, fontsize=8, ha="right", va="bottom"
        )
        ax.axvline(median_matches, color=MUTED, lw=1, ls=":", zorder=1)
        ax.text(
            median_matches * 1.04,
            0.03,
            f"this dataset: {median_matches} matches\nper player (median)",
            color=MUTED,
            fontsize=8,
            ha="left",
            va="bottom",
        )
        for shade, s in zip(RAMP, curve["skills"], strict=True):
            p = curve["power"][str(s)]
            ax.plot(
                m,
                p,
                color=shade,
                lw=2,
                marker="o",
                ms=4.5,
                mec="white",
                mew=1.2,
                zorder=3,
                label=f"{s:g}",
            )
            ax.annotate(
                f"skill {s:g}",
                (m[0], p[0]),
                xytext=(-6, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=8,
                color=INK,
            )
        ax.set_xscale("log")
        ax.set_xticks(m, [str(x) for x in m])
        ax.minorticks_off()
        ax.set_xlim(m[0] / 1.45, m[-1] * 1.12)
        ax.set_ylim(0, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0 %", "25 %", "50 %", "75 %", "100 %"])
        ax.set_xlabel("Matches per player", color=INK, fontsize=9)
        ax.set_ylabel("Chance the kit finds the skill", color=INK, fontsize=9)
        tidy(ax, "y")
        ax.legend(
            title="Planted skill (in SD of one\nmatch's noise)",
            frameon=False,
            fontsize=8,
            title_fontsize=8,
            loc="center right",
            bbox_to_anchor=(1.0, 0.42),
            labelcolor=INK,
        )
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, facecolor="white")
    finally:
        plt.close(fig)
    return path


def scan_profile(
    prof: list[dict],
    path: Path,
    groups: tuple[str, ...],
    x_label: str,
    width_px: int = 1600,
    dpi: int = 200,
    row_in: float = 0.24,
) -> Path:
    """Head-scanning profile: one row per player (label, mean, lo95, hi95, position_mean), grouped
    by position in `groups` order, sorted within a group; a dashed mark at each group's mean.
    Descriptive, within one match."""
    rows: list[dict | str] = []
    for g in groups:
        members = sorted((p for p in prof if p["position_group"] == g), key=lambda p: -p["mean"])
        if members:
            rows.append(g)
            rows.extend(members)
    n = len(rows)
    w = width_px / dpi
    fig, ax = plt.subplots(figsize=(w, max(3.0, n * row_in + 1.2)), dpi=dpi)
    try:
        span: dict[str, list[int]] = {}
        for i, r in enumerate(rows):
            y = n - 1 - i
            if isinstance(r, str):
                ax.text(
                    0.0,
                    y,
                    r,
                    transform=ax.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    fontsize=9,
                    color=MUTED,
                    fontweight="bold",
                )
                current = r
                span[current] = []
                continue
            span[current].append(y)
            ax.plot(
                [r["lo95"], r["hi95"]], [y, y], color=FAIL, lw=2.2, solid_capstyle="round", zorder=2
            )
            ax.scatter([r["mean"]], [y], s=42, color=ACCENT, edgecolor="white", lw=1.0, zorder=3)
            ax.text(
                -0.01,
                y,
                r["label"],
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8,
                color=INK,
            )
        for g, ys in span.items():
            pm = next(p["position_mean"] for p in prof if p["position_group"] == g)
            ax.plot(
                [pm, pm], [min(ys) - 0.4, max(ys) + 0.4], color=MUTED, lw=1.0, ls="--", zorder=1
            )
        ax.set_ylim(-0.8, n - 0.2)
        ax.set_yticks([])
        ax.set_xlim(left=0)
        ax.set_xlabel(x_label, color=INK, fontsize=9)
        tidy(ax, "x")
        ax.spines["left"].set_visible(False)
        handles = [
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                color=ACCENT,
                markeredgecolor="white",
                label="Player's mean",
            ),
            Line2D([], [], color=FAIL, lw=2.2, label="95 % interval"),
            Line2D([], [], color=MUTED, lw=1.0, ls="--", label="Position average"),
        ]
        ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
        fig.tight_layout()
        fig.subplots_adjust(left=0.30)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, facecolor="white")
    finally:
        plt.close(fig)
    return path
