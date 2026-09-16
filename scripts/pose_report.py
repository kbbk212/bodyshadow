"""Phase 2 report: pose coverage, bone-length variance, ground anchoring, smoothing figure.

    uv run python -m scripts.pose_report --config configs/paths.yaml

Reads the Phase 2 tables (`pose_coverage`, `bone_cv`, `height_samples`, `player_bone_medians`,
`pose_clean`) plus `frame_labels`, `frame_meta` and `players`; re-cleans only the one sequence it
plots. Writes `docs/pose_coverage.md` and `docs/figures/phase2_{smoothing,ground,coverage_players}.png`.
"""

import warnings
from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import typer  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.io.joints import KP_ID  # noqa: E402
from bodyshadow.io.stream import iter_by_sequence  # noqa: E402
from bodyshadow.pose.bones import segment_list  # noqa: E402
from bodyshadow.pose.clean import clean_sequence  # noqa: E402

app = typer.Typer(add_completion=False)

# --- report parameters (presentation only; the cleaning itself is configured in configs/pose.yaml)
DIST_BREAKS_M = [5.0, 10.0, 15.0, 20.0, 25.0]
DIST_LABELS = ["0-5 m", "5-10 m", "10-15 m", "15-20 m", "20-25 m", "25 m+"]
MIN_CV_SAMPLES = 50  # player-bone pairs with fewer 5 Hz samples are left out of the CV table
TURN_LAG_FRAMES = 2  # heading change over 2 steps of 0.2 s = 0.4 s (plan: within 0.5 s)
TURN_MIN_SPEED_MPS = 2.0
TURN_CANDIDATES = 40
PLOT_HALF_WINDOW_S = 1.5
PLOT_JOINTS = ("rAnkle", "lAnkle", "rWrist", "lWrist")
MIN_JOINT_COVERAGE = 0.9
XCORR_MAX_LAG = 10
TRACE_PLAYERS = 3
HIST_MIN_EXPOSURE_MIN = 1.0
FIVE_HZ = 5.0
CAM = [
    "cam_x_tl",
    "cam_y_tl",
    "cam_x_tr",
    "cam_y_tr",
    "cam_x_br",
    "cam_y_br",
    "cam_x_bl",
    "cam_y_bl",
]

# --- reference palette (dataviz skill, light mode)
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"  # fmt: skip
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3, fixed order

CAUSES = [
    ("no joints from provider", ~pl.col("has_joints")),
    ("core joint not delivered", ~pl.col("core_raw_ok")),
    ("core joint error above threshold", ~pl.col("error_ok")),
    ("no ground anchor", ~pl.col("ground_ok")),
    ("bone-length flag", ~pl.col("bone_ok")),
    ("gap after cleaning", ~pl.col("usable")),
]


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
            "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
            "axes.titleweight": "bold", "axes.labelsize": 9, "xtick.color": MUTED,
            "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False,
            "legend.fontsize": 8, "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        }
    )  # fmt: skip


def _fmt(v, digits: int, column: str) -> str:
    if v is None:
        return ""
    if column.endswith("_id") or column == "number":
        return str(v)  # identifiers: no thousands separator
    if isinstance(v, float):
        return f"{v:,.{digits}f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def md_table(df: pl.DataFrame, digits: int = 1) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += [
        "| " + " | ".join(_fmt(v, digits, c) for v, c in zip(row, df.columns, strict=True)) + " |"
        for row in df.iter_rows()
    ]
    return "\n".join(lines)


def _inside_footprint(px: pl.Expr, py: pl.Expr) -> pl.Expr:
    """Point inside the camera footprint quadrilateral (tl → tr → br → bl), all in raw cm."""
    c = {n: pl.col(n).cast(pl.Int64) for n in CAM}
    corners = [("tl", "tr"), ("tr", "br"), ("br", "bl"), ("bl", "tl")]
    edges = [
        (c[f"cam_x_{b}"] - c[f"cam_x_{a}"]) * (py - c[f"cam_y_{a}"])
        - (c[f"cam_y_{b}"] - c[f"cam_y_{a}"]) * (px - c[f"cam_x_{a}"])
        for a, b in corners
    ]
    return (pl.all_horizontal([e >= 0 for e in edges]) | pl.all_horizontal([e <= 0 for e in edges])).fill_null(False)  # fmt: skip


def coverage_section(cfg: Config, ids: list[int], fig_dir: Path) -> tuple[list[str], dict]:
    root, pq = cfg.paths.derived_root, cfg.paths.parquet_root
    cause = pl.when(CAUSES[0][1]).then(pl.lit(CAUSES[0][0]))
    for name, cond in CAUSES[1:]:
        cause = cause.when(cond).then(pl.lit(name))
    rx = pl.col("x_cm").cast(pl.Int64) * pl.col("attack_sign").cast(pl.Int64)
    ry = pl.col("y_cm").cast(pl.Int64) * pl.col("attack_sign").cast(pl.Int64)
    d = (
        scan(root, "pose_coverage", ids)
        .join(
            scan(pq, "frame_meta", ids).select("match_id", "frame", *CAM),
            on=["match_id", "frame"],
            how="left",
        )  # fmt: skip
        .select(
            "match_id",
            "player_id",
            "usable",
            cause.otherwise(pl.lit("usable")).alias("cause"),
            _inside_footprint(rx, ry).alias("in_camera"),
            pl.col("dist_ball_m")
            .cut(DIST_BREAKS_M, labels=DIST_LABELS)
            .cast(pl.String)
            .alias("distance"),
        )  # fmt: skip
        .collect()
    )
    pct = (pl.col("usable").mean() * 100).alias("usable %")

    def minutes(col: str) -> pl.Expr:
        return (pl.col(col) / FIVE_HZ / 60).alias(col.replace("_frames", " min"))

    overall = float(d["usable"].mean() * 100)
    by_match = (
        d.group_by("match_id").agg(pl.len().alias("exposure_frames"), pl.col("usable").sum().alias("usable_frames"), pct)  # fmt: skip
        .sort("match_id").with_columns(minutes("exposure_frames"), minutes("usable_frames"))
        .select("match_id", "exposure min", "usable min", "usable %")
    )  # fmt: skip
    band = {label: i for i, label in enumerate(DIST_LABELS)}
    by_distance = (
        d.group_by("distance")
        .agg(pl.len().alias("defender-frames"), pct)
        .sort(pl.col("distance").replace_strict(band, default=len(band), return_dtype=pl.Int32))
    )
    by_camera = (
        d.group_by("in_camera").agg(pl.len().alias("defender-frames"), pct)
        .with_columns(pl.when(pl.col("in_camera")).then(pl.lit("inside camera view")).otherwise(pl.lit("outside camera view")).alias("where"))  # fmt: skip
        .select("where", "defender-frames", "usable %").sort("where")
    )  # fmt: skip
    order = {name: i for i, (name, _) in enumerate(CAUSES)} | {"usable": len(CAUSES)}
    causes = (
        d.group_by("cause").agg(pl.len().alias("defender-frames"))
        .with_columns((pl.col("defender-frames") / d.height * 100).alias("share %"))
        .sort(pl.col("cause").replace_strict(order, return_dtype=pl.Int32))
    )  # fmt: skip
    players = scan(pq, "players", ids).select("match_id", "player_id", "number", "role_name").collect()  # fmt: skip
    by_player = (
        d.group_by("match_id", "player_id")
        .agg(pl.len().alias("exposure_frames"), pl.col("usable").sum().alias("usable_frames"), pct)
        .join(players, on=["match_id", "player_id"], how="left")
        .with_columns(minutes("exposure_frames"), minutes("usable_frames"))
        .sort("usable min", descending=True)
        .select("match_id", "player_id", "number", "role_name", "exposure min", "usable min", "usable %")
    )  # fmt: skip

    shares = by_player.filter(pl.col("exposure min") >= HIST_MIN_EXPOSURE_MIN)[
        "usable %"
    ].to_numpy()
    _style()
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=int(cfg.figures.dpi))
    ax.hist(shares, bins=np.arange(0, 105, 5), color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    ax.axvline(overall, color=INK_2, linewidth=1)
    ax.text(overall - 1, ax.get_ylim()[1] * 0.97, f"all defender-frames: {overall:.0f} %", ha="right", va="top", color=INK_2, fontsize=8)  # fmt: skip
    ax.set(xlabel="usable share of a defender's exposure (%)", ylabel="defenders", xlim=(0, 100))
    ax.set_title(f"Usable pose per defender ({len(shares)} defenders with >= {HIST_MIN_EXPOSURE_MIN:g} min exposure)", loc="left")  # fmt: skip
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "phase2_coverage_players.png")
    plt.close(fig)

    lines = [
        "## 1. Coverage",
        "",
        f"**Usable defender-frames: {overall:.1f} %** of {d.height:,} defensive defender-frames within "
        f"{cfg.stream.defender_radius_m:g} m of the ball (5 Hz, both pose matches). *This is the README number.*",
        "",
        "A defender-frame is usable when all core joints (" + ", ".join(cfg.pose.core_joints) + ") and the "
        "torso and both thighs are present after cleaning, none of them is flagged by the bone-length check, "
        "and the frame has a valid ground anchor.",
        "",
        "### By match", "", md_table(by_match), "",
        "### By distance to the ball", "", md_table(by_distance), "",
        "### Inside vs outside the camera view",
        "",
        "Pose exists only for players the broadcast camera sees, so coverage is camera-driven — this is the "
        "selection-bias evidence: usable frames over-represent play near the ball.",
        "", md_table(by_camera), "",
        "### Why defender-frames are lost (first failing check)", "", md_table(causes), "",
        "### By player",
        "",
        "![usable share per defender](figures/phase2_coverage_players.png)",
        "", md_table(by_player), "",
    ]  # fmt: skip
    return lines, {"usable_pct": overall, "defender_frames": d.height}


def cv_section(cfg: Config, ids: list[int]) -> tuple[list[str], dict]:
    names = [s[0] for s in segment_list(cfg.anthropometry.segments)]

    def cv(stage: str, n: str) -> pl.Expr:
        mean = pl.col(f"sum_{stage}") / pl.col(n)
        var = (pl.col(f"sumsq_{stage}") / pl.col(n) - mean * mean).clip(lower_bound=0)
        return (
            pl.when(pl.col(n) >= MIN_CV_SAMPLES).then(var.sqrt() / mean * 100).alias(f"cv_{stage}")
        )

    per = (
        scan(cfg.paths.derived_root, "bone_cv", ids)
        .group_by("match_id", "player_id", "bone")
        .agg(pl.exclude("sequence_id").cast(pl.Float64).sum())
        .with_columns(
            cv("raw", "n_raw"),
            cv("clean", "n_clean"),
            cv("raw_both", "n_both"),
            cv("clean_both", "n_both"),
        )  # fmt: skip
        .collect()
    )
    table = (
        per.group_by("bone")
        .agg(
            pl.col("cv_raw").drop_nulls().len().alias("players"),
            pl.col("cv_raw").median().alias("before %"),
            pl.col("cv_clean").median().alias("after %"),
            pl.col("cv_raw_both").median().alias("same frames: before %"),
            pl.col("cv_clean_both").median().alias("same frames: after %"),
        )
        .with_columns(((1 - pl.col("after %") / pl.col("before %")) * 100).alias("reduction %"))
        .with_columns(pl.col("bone").cast(pl.Int64).replace_strict(dict(enumerate(names)), return_dtype=pl.String))
        .sort("bone")
        .select("bone", "players", "before %", "after %", "reduction %", "same frames: before %", "same frames: after %")
    )  # fmt: skip
    m = {c: float(per[c].median()) for c in ("cv_raw", "cv_clean", "cv_raw_both", "cv_clean_both")}
    reduction = (1 - m["cv_clean"] / m["cv_raw"]) * 100
    lines = [
        "## 2. Bone-length variance",
        "",
        "Real bones do not change length, so the spread of a player's bone length over the match "
        "(coefficient of variation, CV) measures noise in the pose.",
        "",
        f"- **All samples: {m['cv_raw']:.1f} % before → {m['cv_clean']:.1f} % after cleaning "
        f"({reduction:.0f} % reduction).** Median over player-bone pairs with >= {MIN_CV_SAMPLES} "
        "samples. The reduction comes from removing bad measurements — high-error joints, frames "
        "without a plausible ground anchor, and bone-length outliers.",
        f"- **Same frames only: {m['cv_raw_both']:.1f} % → {m['cv_clean_both']:.1f} %.** On frames "
        "present both before and after, cleaning leaves the spread essentially unchanged: the "
        "provider's pose is already smooth, so smoothing is kept light "
        f"({cfg.pose.savgol_window_frames} frames = {cfg.pose.savgol_window_frames / cfg.data.pose_fps:.2f} s, "
        "cubic). In a tuning check on a sample of sequences (15 Sep), the planned 11-frame window "
        "blurred fast limb motion and *raised* the same-frames spread from 5.4 % to 6.1 %.",
        "", md_table(table), "",
    ]  # fmt: skip
    return lines, {"cv_before_pct": m["cv_raw"], "cv_after_pct": m["cv_clean"], "cv_reduction_pct": reduction, "cv_same_frames_before_pct": m["cv_raw_both"], "cv_same_frames_after_pct": m["cv_clean_both"]}  # fmt: skip


def ground_section(cfg: Config, ids: list[int], fig_dir: Path) -> tuple[list[str], dict]:
    root = cfg.paths.derived_root
    off = (
        scan(root, "pose_clean", ids)
        .filter(pl.col("kp") == KP_ID["neck"])
        .select("match_id", "frame", "player_id", "ground_offset_cm")
        .drop_nulls("ground_offset_cm")
        .collect(engine="streaming")
    )
    q = off["ground_offset_cm"].cast(pl.Float32)
    drift = off.group_by("match_id", "player_id").agg(
        (pl.col("ground_offset_cm").quantile(0.95) - pl.col("ground_offset_cm").quantile(0.05)).alias("drift"),
        pl.len().alias("n"),
    )  # fmt: skip
    hs = scan(root, "height_samples", ids).filter(pl.col("upright")).collect()

    def quantiles(col: str) -> list[float]:
        return [float(hs[col].drop_nulls().quantile(p)) for p in (0.05, 0.25, 0.5, 0.75, 0.95)]

    head = pl.DataFrame(
        {"head top": ["raw (provider datum)", "ground-anchored"],
         **{k: [r, a] for k, r, a in zip(["p5 m", "p25 m", "median m", "p75 m", "p95 m"], quantiles("head_top_raw_m"), quantiles("head_top_m"), strict=True)}}
    ).with_columns((pl.col("p75 m") - pl.col("p25 m")).alias("IQR m"))  # fmt: skip
    mad = (
        hs.drop_nulls("head_top_m").group_by("match_id", "player_id")
        .agg((pl.col("head_top_m") - pl.col("head_top_m").median()).abs().median().alias("mad"))
    )  # fmt: skip
    med = scan(root, "player_bone_medians", ids).select("match_id", "player_id", "height_est_m").unique().collect()  # fmt: skip
    est = med["height_est_m"].drop_nulls()

    _style()
    top = (
        off.group_by("match_id", "player_id").len().sort("len", descending=True).head(TRACE_PLAYERS)
    )
    fig, axes = plt.subplots(TRACE_PLAYERS, 1, figsize=(8, 1.9 * TRACE_PLAYERS), dpi=int(cfg.figures.dpi), sharex=True, sharey=True)  # fmt: skip
    for ax, (mid, pid, _) in zip(np.atleast_1d(axes), top.iter_rows(), strict=False):
        tr = off.filter((pl.col("match_id") == mid) & (pl.col("player_id") == pid)).sort("frame")
        t = tr["frame"].to_numpy() / cfg.data.tracking_fps / 60
        y = tr["ground_offset_cm"].to_numpy().astype(float)
        breaks = np.flatnonzero(np.diff(tr["frame"].to_numpy()) > 2) + 1  # gaps -> separate strokes
        ax.plot(np.insert(t, breaks, np.nan), np.insert(y, breaks, np.nan), color=SERIES[0], linewidth=1)  # fmt: skip
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_ylabel("offset (cm)")
        ax.set_title(f"defender {pid}, match {mid}", loc="left", fontsize=9, fontweight="normal", color=INK_2)  # fmt: skip
    np.atleast_1d(axes)[-1].set_xlabel("match time (min)")
    fig.suptitle("Ground offset removed from z over the match (3 most-covered defenders)", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(fig_dir / "phase2_ground.png")
    plt.close(fig)

    lines = [
        "## 3. Ground anchoring",
        "",
        f"Offset subtracted from z (cm): p5 {q.quantile(0.05):.0f}, median {q.median():.0f}, p95 "
        f"{q.quantile(0.95):.0f}. Within-player drift over the match (p95 − p5 of the offset): median "
        f"{drift['drift'].median():.0f} cm, p90 {drift['drift'].quantile(0.9):.0f} cm.",
        "",
        "![ground offset traces](figures/phase2_ground.png)",
        "",
        "Top-of-head height on upright frames, before and after anchoring:",
        "", md_table(head, 2), "",
        f"Height estimate (median anchored head top over upright frames, valid range "
        f"{cfg.pose.height_valid_range_m[0]:.2f}–{cfg.pose.height_valid_range_m[1]:.2f} m): "
        f"{est.len()} of {med.height} players have one; median {est.median():.2f} m "
        f"(p10 {est.quantile(0.1):.2f}, p90 {est.quantile(0.9):.2f}). Each player appears in one "
        f"match, so it is a one-match estimate: its within-player MAD is {mad['mad'].median() * 100:.1f} cm (median).",
        "",
    ]  # fmt: skip
    return lines, {"height_players": est.len(), "offset_median_cm": float(q.median())}


def _causal_mean(x: np.ndarray, window: int) -> np.ndarray:
    padded = np.concatenate([np.full(window - 1, np.nan, dtype=np.float32), x])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN window at a run start -> NaN
        return np.nanmean(sliding_window_view(padded, window), axis=-1)


def _lag(reference: np.ndarray, other: np.ndarray) -> int:
    """Lag (frames) maximising the correlation of velocities; positive = `other` is late."""
    v_ref, v_other = np.diff(reference), np.diff(other)
    ok = np.isfinite(v_ref) & np.isfinite(v_other)
    best, best_r = 0, -np.inf
    for k in range(-XCORR_MAX_LAG, XCORR_MAX_LAG + 1):
        a, b = v_ref, np.roll(v_other, -k)
        m = ok & np.roll(ok, -k)
        m[:XCORR_MAX_LAG] = m[-XCORR_MAX_LAG:] = False
        if m.sum() > 10:
            r = np.corrcoef(a[m], b[m])[0, 1]
            if r > best_r:
                best, best_r = k, r
    return best


def smoothing_section(cfg: Config, match_id: int, fig_dir: Path) -> tuple[list[str], dict]:
    root = cfg.paths.derived_root
    fps = int(cfg.data.pose_fps)
    dt = 1 / FIVE_HZ
    grp = ["sequence_id", "player_id"]
    lag = TURN_LAG_FRAMES
    cands = (
        scan(root, "pose_coverage", [match_id]).filter(pl.col("usable"))
        .join(scan(root, "frame_labels", [match_id]).select("frame", "sequence_id"), on="frame")
        .select(*grp, "frame", (pl.col("x_cm") / 100).alias("x"), (pl.col("y_cm") / 100).alias("y"))
        .sort(*grp, "frame").collect()
        .with_columns(((pl.col("x") - pl.col("x").shift()) / dt).over(grp).alias("vx"), ((pl.col("y") - pl.col("y").shift()) / dt).over(grp).alias("vy"), (pl.col("frame") - pl.col("frame").shift(lag)).over(grp).alias("span"))  # fmt: skip
        .with_columns(pl.arctan2("vy", "vx").alias("h"), (pl.col("vx") ** 2 + pl.col("vy") ** 2).sqrt().alias("speed"))  # fmt: skip
        .with_columns((pl.col("h") - pl.col("h").shift(lag)).over(grp).alias("dh"), pl.col("speed").shift(lag).over(grp).alias("speed_before"))  # fmt: skip
        .filter((pl.col("span") == 2 * lag) & (pl.col("speed") >= TURN_MIN_SPEED_MPS) & (pl.col("speed_before") >= TURN_MIN_SPEED_MPS))  # fmt: skip
        .with_columns(pl.arctan2(pl.col("dh").sin(), pl.col("dh").cos()).abs().alias("turn"))
        .sort("turn", descending=True).unique(subset=grp, keep="first", maintain_order=True)
        .head(TURN_CANDIDATES)
    )  # fmt: skip
    medians = scan(root, "player_bone_medians", [match_id]).collect()
    half = int(PLOT_HALF_WINDOW_S * fps)
    window = int(cfg.pose.savgol_window_frames)
    for sid, pid, frame, turn in cands.select(*grp, "frame", "turn").iter_rows():
        sf = next(iter_by_sequence(cfg, match_id, skip=lambda m, s, sid=sid: s != sid, subsample_hz=fps), None)  # fmt: skip
        if sf is None or pid not in sf.player_ids:
            continue
        res = clean_sequence(sf, medians, cfg, keep_intermediate=True)
        p = int(np.flatnonzero(sf.player_ids == pid)[0])
        centre = int(
            np.searchsorted(sf.pose_frames, frame * 5 // 2 - lag * 5 // 2)
        )  # turn starts ~lag steps earlier
        lo, hi = max(0, centre - half), min(sf.pose_frames.size, centre + half)
        for joint in PLOT_JOINTS:
            k = sf.kp_names.index(joint)
            raw = res.raw[lo:hi, p, k]
            clean = res.clean[lo:hi, p, k]
            thin = max(np.isnan(raw[:, 0]).mean(), np.isnan(clean[:, 0]).mean())
            if hi - lo < half or thin > 1 - MIN_JOINT_COVERAGE:
                continue
            causal = np.stack([_causal_mean(raw[:, a], window) for a in range(2)], axis=1)
            t = (sf.pose_frames[lo:hi] - sf.pose_frames[centre]) / fps
            lag_clean = max((_lag(raw[:, a], clean[:, a]) for a in range(2)), key=abs)
            lag_causal = max((_lag(raw[:, a], causal[:, a]) for a in range(2)), key=abs)

            def jitter(x: np.ndarray) -> float:
                """Median |second difference| of the joints, in cm."""
                return float(np.nanmedian(np.linalg.norm(np.diff(x, 2, axis=0), axis=-1)) * 100)

            _style()
            fig, axes = plt.subplots(2, 1, figsize=(8, 5), dpi=int(cfg.figures.dpi), sharex=True)
            for a, (ax, label) in enumerate(zip(axes, ("x (m, attack direction)", "y (m)"), strict=True)):  # fmt: skip
                ax.plot(t, raw[:, a], linestyle="none", marker="o", markersize=3, color=MUTED, label="raw (25 fps)")  # fmt: skip
                ax.plot(t, causal[:, a], color=SERIES[1], linewidth=2, linestyle=(0, (4, 2)), label=f"moving average of the past {window} frames (lags)")  # fmt: skip
                ax.plot(t, clean[:, a], color=SERIES[0], linewidth=2, label=f"cleaned: Savitzky-Golay, {window} frames centred")  # fmt: skip
                ax.axvline(0, color=AXIS, linewidth=1)
                ax.set_ylabel(label)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncols=3)
            axes[1].set_xlabel("seconds from the direction change")
            axes[0].set_title(f"{joint} of defender {pid} through a {np.degrees(turn):.0f}° direction change (match {match_id}, sequence {sid})", loc="left")  # fmt: skip
            fig.tight_layout(rect=(0, 0.07, 1, 1))
            fig.savefig(fig_dir / "phase2_smoothing.png")
            plt.close(fig)
            lines = [
                "## 4. Smoothing without lag",
                "",
                "![before/after smoothing](figures/phase2_smoothing.png)",
                "",
                f"Selected automatically: the sharpest direction change ({np.degrees(turn):.0f}° within "
                f"{lag * dt:.1f} s at >= {TURN_MIN_SPEED_MPS:g} m/s) of a usable defender whose {joint} is "
                f"covered >= {MIN_JOINT_COVERAGE:.0%} of the ±{PLOT_HALF_WINDOW_S:g} s window. Velocity "
                f"cross-correlation with the raw signal peaks at lag **{lag_clean} frames** for the cleaned "
                f"trajectory and **{lag_causal} frames ({lag_causal / fps:.2f} s)** for the moving average. "
                f"Frame-to-frame jitter (median |second difference|, all joints of this defender in the "
                f"window): {jitter(res.raw[lo:hi, p]):.1f} cm raw → {jitter(res.clean[lo:hi, p]):.1f} cm cleaned.",
                "",
            ]  # fmt: skip
            return lines, {"lag_clean": lag_clean, "lag_causal": lag_causal}
    return ["## 4. Smoothing without lag", "", "No candidate direction change had enough joint coverage.", ""], {}  # fmt: skip


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    out: Annotated[Path | None, typer.Option(help="Report path (default docs/pose_coverage.md).")] = None,
) -> None:  # fmt: skip
    cfg = load_config(config)
    ids = [int(m) for m in cfg.data.pose_match_ids]
    out = out or cfg.root / "docs" / "pose_coverage.md"
    fig_dir = out.parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Pose coverage and cleaning report (Phase 2)",
        "",
        f"Generated by `scripts/pose_report.py` from the cleaned pose of matches {', '.join(map(str, ids))} "
        f"(config hash `{cfg.hash(['data', 'stream', 'pose', 'anthropometry'])[:10]}`).",
        "",
    ]  # fmt: skip
    summary: dict = {}
    for section in (
        lambda: coverage_section(cfg, ids, fig_dir),
        lambda: cv_section(cfg, ids),
        lambda: ground_section(cfg, ids, fig_dir),
        lambda: smoothing_section(cfg, ids[0], fig_dir),
    ):
        part, stats = section()
        lines += part
        summary |= stats
    out.write_text("\n".join(lines), encoding="utf-8")
    typer.echo({k: round(v, 2) if isinstance(v, float) else v for k, v in summary.items()})


if __name__ == "__main__":
    app()
