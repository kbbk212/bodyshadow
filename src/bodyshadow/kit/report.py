"""The kit's one-page report and figure (phase 8 §5.D)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bodyshadow.viz.style import ACCENT, GRID, INK, MUTED  # noqa: E402

LABELS = {"a": "raw", "b": "position removed", "c": "position and team-match removed"}


def _row(name: str, t: dict) -> str:
    need = t["matches_needed_0_8"]
    need_s = "never" if not np.isfinite(need) else f"{need:.0f}"
    return f"| {name} | {t['n']} | {t['r_full']:+.2f} | [{t['lo95']:+.2f}, {t['hi95']:+.2f}] | {t['p_lo_one_sided']:+.2f} | {'yes' if t['passes'] else 'no'} | {need_s} |"


def markdown(r) -> str:
    c0, c4 = r.c0, r.c4
    lines = [
        f"# Kit report: {r.name}",
        "",
        f"**Verdict: `{r.verdict}`.** {r.sentence}",
        "",
        "## C0: what the table can show",
        "",
        f"{c0['player_matches']} player-matches, {c0['players']} players, {c0['matches']} matches. {c0['players_two_matches']} players appear in two or more matches; "
        f"{c0['players_qualifying']} have enough exposure in both halves to be tested. Matches per player: median {c0['matches_per_player_median']:.0f}, maximum {c0['matches_per_player_max']}.",
    ]
    if c0["bound_warning"]:
        lines += [
            "",
            f"**Warning:** {c0['share_at_bound']:.0%} of values sit at the table's minimum or maximum. A capped or floored metric hardly varies, and the power check below cannot see that.",
        ]
    lines += [
        "",
        "## C1: does it hold from one match to the next?",
        "",
        "Odd vs even matches in time, split-half reliability stepped up to full length (`r_full`), players resampled. "
        "It passes when the one-sided 5th percentile is above 0. Variant (b) decides.",
        "",
        "| Variant | Players | r_full | 95 % interval | 5th percentile | Passes | Matches for 0.8 |",
        "|---|---|---|---|---|---|---|",
        *[_row(LABELS[v], r.c1[v]) for v in ("a", "b", "c")],
        "",
        "## C2: could the test see a real difference?",
        "",
        "Chance that (b) passes if players truly differ by the given share of the spread.",
        "",
        "| Player effect (SD) | Power |",
        "|---|---|",
        *[f"| {k:.2f} | {v:.2f} |" for k, v in r.c2.items()],
    ]
    if r.c3:
        lines += [
            "",
            "## C3: placebo",
            "",
            "| Placebo | Players | r_full | 95 % interval | 5th percentile | Passes | Matches for 0.8 |",
            "|---|---|---|---|---|---|---|",
        ]
        lines += [_row(c, t) for c, t in r.c3.items()]
    lines += ["", "## C4: is it linked to the outcome in other matches?", ""]
    if c4 is None:
        lines.append(
            "No outcome table was given, so the metric cannot reach `performance_candidate`."
        )
    elif not np.isfinite(c4.get("r", np.nan)):
        lines.append(f"Too few rows to test ({c4['n_rows']}).")
    else:
        lines.append(
            f"r = {c4['r']:+.2f} [{c4['lo95']:+.2f}, {c4['hi95']:+.2f}], {c4['n_rows']} player-matches, {c4['n_players']} players. "
            f"Smallest |r| this sample would detect with 80 % power: {c4['mdc']:.2f}."
        )
    lines += [
        "",
        "See `docs/kit.md` for what each check means and `docs/pitfalls.md` for traps that fool these tests.",
        "",
    ]
    return "\n".join(lines)


def figure(r, path: Path) -> Path:
    """Odd vs even matches, position removed, one point per player."""
    h = r.halves
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    try:
        if h is not None and h.height:
            a, b = h["a"].to_numpy(), h["b"].to_numpy()
            ax.scatter(a, b, s=18, color=ACCENT, alpha=0.75, edgecolor="white", linewidth=0.6)
            lim = np.nanmax(np.abs(np.concatenate([a, b]))) * 1.08 or 1.0
            ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1, ls="--")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
        t = r.c1["b"]
        ax.set_title(f"{r.name}: r_full {t['r_full']:+.2f} [{t['lo95']:+.2f}, {t['hi95']:+.2f}]", fontsize=10, color=INK, loc="left")  # fmt: skip
        ax.set_xlabel("Odd matches (position removed)", color=INK)
        ax.set_ylabel("Even matches (position removed)", color=INK)
        ax.grid(color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    finally:
        plt.close(fig)
    return path
