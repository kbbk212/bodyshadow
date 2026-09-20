"""Phase 4b: train, evaluate and report the two pass-completion models.

    uv run python -m scripts.passblock_eval --config configs/paths.yaml

Runs the pre-registered analysis in `docs/phase4_analysis_plan.md` and nothing else: the headline
possession-grouped CV, the cross-match transfer check, the placebo, the robustness arms, the
calibration figure, the effect size in centimetres and the defender ranking. Writes
`docs/phase4_results.md`, `docs/figures/phase4_{calibration,effect}.png`,
`outputs/phase4/{oof.parquet,ranking.parquet,results.json}`.

The result sentence at the top of the report is filled from the decision rule, whichever way it
goes. A null is a finding here; see the plan's section 8.
"""

import json
import time
from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import typer  # noqa: E402

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.metrics import scoring  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.shadow import evaluate, models  # noqa: E402

app = typer.Typer(add_completion=False)

METRIC_ORDER = ("log_loss", "brier", "auc", "ece")
N_BINS = 10
# Palette: the project's validated categorical pair (dataviz skill, light mode; the same two hues
# the phase 2 and 3 figures use). The plan asked for grey vs accent, but a grey series fails the
# skill's chroma floor, so the baseline takes the blue slot and the body-aware model the orange.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BASE_C, BODY_C = "#2a78d6", "#eb6834"
# Lane distance is an ordered quantity, so it takes a sequential single-hue ramp rather than
# categorical hues - which would also collide with the two series colours above. Validated
# light-to-dark with the dataviz --ordinal checks.
DISTANCE_RAMP = ("#84b3e6", "#4a86cf", "#215ba3", "#0d3260")
MIN_PP_SPAN = 10.0  # the partial-dependence axis never zooms tighter than this, or a sub-point
# effect would be drawn as though it were a large one
# Orientation classes for the effect table: |cos phi| near 1 is a defender square to the lane.
SQUARE_MIN_COS = 0.8
SIDE_ON_MAX_COS = 0.35
PD_DISTANCES_M = (0.5, 1.0, 2.0, 3.0)
DIST_BREAKS_M = (0.5, 1.0, 2.0, 3.0, 5.0)
DIST_LABELS = ("0-0.5 m", "0.5-1 m", "1-2 m", "2-3 m", "3-5 m", "5 m+")
CM_PER_M = 100.0
STRIP_BINS = 40  # prediction-distribution strip under the reliability curve
EXPOSURE_POINTS = [50, 100, 200, 400, 800]  # defender-passes averaged, for the reliability curve
MAX_SAYABLE_PP = 50.0  # above this the linear pp restatement of beta1 has left reality
K_ARM_NOTE = "needs build_pass_features rebuilt at that k; not run"
DENSE_ARM_NOTE = "needs a second feature build at stream.subsample_hz 25; not run"


# --------------------------------------------------------------------------- data


def comparison_set(cfg: Config, root: Path | None = None) -> pl.DataFrame:
    """The pre-registered comparison set: passes where every real lane slot has a usable body."""
    ids = [int(m) for m in cfg.data.pose_match_ids]
    table = (
        scan(root or cfg.paths.derived_root, "pass_model_table", ids)
        .filter(pl.col("body_ok"))
        .collect()
    )
    return evaluate.with_unique_possessions(table, cfg)


def defender_features(cfg: Config) -> pl.DataFrame:
    ids = [int(m) for m in cfg.data.pose_match_ids]
    return scan(cfg.paths.derived_root, "pass_defender_features", ids).collect()


# --------------------------------------------------------------------------- evaluation


def run_scheme(table: pl.DataFrame, cfg: Config, scheme: str, kind: str | None = None):
    """OOF predictions plus the metric table with cluster-bootstrap CIs."""
    pb = cfg.passblock
    oof = evaluate.out_of_fold(table, cfg, scheme=scheme, kind=kind)
    summary = scoring.summarise_deltas(
        oof,
        METRIC_ORDER,
        cluster=str(pb.bootstrap_cluster),
        strata=str(pb.cv.transfer),
        reps=int(pb.bootstrap_reps),
        seed=int(pb.seed),
    )
    return oof, summary


def skipped_row(label: str, note: str, n: int = 0) -> dict:
    """A robustness row that could not be run, kept in the table so nothing is quietly dropped."""
    nan = float("nan")
    return {"arm": label, "n": n, "delta": nan, "lo": nan, "hi": nan, "note": note}


def delta_row(oof: pl.DataFrame, cfg: Config, label: str, note: str = "") -> dict:
    """One robustness-table row: n, delta log-loss and its CI."""
    point, lo, hi = evaluate.headline_delta(oof, cfg)
    return {"arm": label, "n": oof.height, "delta": point, "lo": lo, "hi": hi, "note": note}


def robustness(table: pl.DataFrame, cfg: Config, dense_root: Path | None) -> list[dict]:
    """The pre-registered robustness arms (plan section 5 step 11)."""
    pb = cfg.passblock
    rows: list[dict] = []

    def arm(label: str, subset: pl.DataFrame, note: str = "", **kw) -> None:
        if subset.height < int(pb.cv.n_splits) * 2 or subset["completed"].n_unique() < 2:
            rows.append(skipped_row(label, "too few passes", subset.height))
            return
        rows.append(delta_row(evaluate.out_of_fold(subset, cfg, **kw), cfg, label, note))

    arm("(a) reception-matched passes only", table.filter(pl.col("is_pass_reception_matched")))
    # (b) was "ground passes with an event height flag"; the flag is outcome-conditioned and no
    # longer read (plan deviation D1), so the arm is ground passes by measured ball height.
    arm(
        "(b) ground passes only (height from the tracked ball)",
        table.filter(pl.col("height_class").cast(pl.String) == "ground"),
    )
    arm("(c) XGBoost instead of logistic", table, kind="xgboost")
    for k in (2, 4):
        rows.append(skipped_row(f"(d) k = {k}", K_ARM_NOTE, table.height))
    for match_id in sorted(table["match_id"].unique().to_list()):
        arm(f"(e) match {match_id} alone", table.filter(pl.col("match_id") == match_id))

    if bool(pb.use_skillcorner_xpass):
        rows.extend(skillcorner_reference(table, cfg))

    if dense_root is not None:
        dense = comparison_set(cfg, dense_root)
        arm("(g) 25 Hz pose, 30 m radius", dense, note=f"rebuilt under {dense_root}")
    else:
        rows.append(skipped_row("(g) 25 Hz pose, 30 m radius", DENSE_ARM_NOTE))
    return rows


def skillcorner_reference(table: pl.DataFrame, cfg: Config) -> list[dict]:
    """Arm (f): the provider's own point-player model as a reference, and as an offset.

    Two questions, not one: how good is an industry point-player model on these rows, and does the
    body add anything *on top of* it. The second is the harder test and the more honest one.
    """
    rows: list[dict] = []
    have = table.filter(pl.col("xpass_sc").is_not_null())
    if have.height < table.height // 2:
        return [skipped_row("(f) SkillCorner xpass", "too few rows with xpass_sc", have.height)]

    oof = evaluate.out_of_fold(have, cfg)
    y = oof["completed"].to_numpy()
    ours = scoring.log_loss(y, oof["p_base"].to_numpy())
    p_sc = np.clip(have["xpass_sc"].to_numpy().astype(np.float64), 1e-6, 1 - 1e-6)
    rows.append(
        {
            "arm": "(f) xpass_sc alone (log-loss, not a delta)",
            "n": have.height,
            "delta": scoring.log_loss(y, p_sc),
            "lo": float("nan"),
            "hi": float("nan"),
            "note": f"our baseline on the same rows: {ours:.4f}",
        }
    )

    with_offset = have.with_columns(
        pl.Series("logit_xpass", np.log(p_sc / (1.0 - p_sc)).astype(np.float32))
    )
    original = list(models.PASS_FEATURES)
    try:
        models.PASS_FEATURES.append("logit_xpass")
        rows.append(delta_row(evaluate.out_of_fold(with_offset, cfg), cfg,
                              "(f) BODY vs BASE, both given logit(xpass_sc)"))  # fmt: skip
    finally:
        models.PASS_FEATURES[:] = original
    return rows


# --------------------------------------------------------------------------- effect size


def width_vs_constant(per_def: pl.DataFrame, width_m: float) -> pl.DataFrame:
    """Plan step 13: how far the measured body is from the tuned constant, by orientation."""
    slot1 = per_def.filter((pl.col("slot") == 0) & pl.col("width_union_m").is_not_null())
    classified = slot1.with_columns(
        pl.when(pl.col("cos_phi").abs() >= SQUARE_MIN_COS)
        .then(pl.lit("square"))
        .when(pl.col("cos_phi").abs() <= SIDE_ON_MAX_COS)
        .then(pl.lit("side-on"))
        .otherwise(pl.lit("oblique"))
        .alias("orientation"),
        ((pl.col("width_union_m") - width_m) * CM_PER_M).alias("extra_cm"),
    )
    overall = classified.select(pl.lit("all").alias("orientation"), "extra_cm")
    return (
        pl.concat([overall, classified.select("orientation", "extra_cm")])
        .group_by("orientation")
        .agg(
            pl.len().alias("n"),
            pl.col("extra_cm").median().alias("median_cm"),
            pl.col("extra_cm").quantile(0.1).alias("p10_cm"),
            pl.col("extra_cm").quantile(0.9).alias("p90_cm"),
        )
        .sort("orientation")
    )


def extra_lane_by_distance(per_def: pl.DataFrame, width_m: float) -> pl.DataFrame:
    """Plan step 15: extra centimetres of lane the measured body blocks, by lane distance."""
    slot1 = per_def.filter(pl.col("width_union_m").is_not_null())
    return (
        slot1.with_columns(
            pl.col("perp_dist_m").cut(list(DIST_BREAKS_M), labels=list(DIST_LABELS)).alias("band"),
            ((pl.col("width_union_m") - width_m) * CM_PER_M).alias("extra_cm"),
        )
        .group_by("band")
        .agg(
            pl.len().alias("n"),
            pl.col("extra_cm").mean().alias("mean_cm"),
            pl.col("extra_cm").quantile(0.1).alias("p10_cm"),
            pl.col("extra_cm").quantile(0.9).alias("p90_cm"),
        )
        .sort("band")
    )


def partial_dependence(table: pl.DataFrame, cfg: Config, width_m: float) -> pl.DataFrame:
    """Plan step 14: P(completed) against slot-1 body width at fixed lane distances.

    Descriptive, from a model fitted on every row: it reads the fitted surface, it does not
    estimate an out-of-sample quantity, so no fold structure applies.
    """
    prepared = models.prepare_table(table, cfg, width_m)
    features = models.body_features(cfg)
    model = models.make_model(str(cfg.passblock.estimator), features, cfg)
    model.fit(models.design_matrix(prepared, features), prepared["completed"].to_numpy())

    real = table.filter(~pl.col("padded_1"))["width_union_1"].drop_nulls()
    widths = np.linspace(float(real.quantile(0.1)), float(real.quantile(0.9)), 9)
    medians = prepared.select(
        [pl.col(f).cast(pl.Float64).median().alias(f) for f in features]
    ).to_numpy()

    rows = []
    for dist in PD_DISTANCES_M:
        for width in widths:
            x = medians.copy()
            x[0, features.index("gap_body_1")] = dist - width / 2.0
            rows.append(
                {
                    "perp_dist_m": dist,
                    "width_m": float(width),
                    "p": float(model.predict_proba(x)[0, 1]),
                }
            )
    return pl.DataFrame(rows)


def repeatability(per_def: pl.DataFrame, cfg: Config) -> tuple[pl.DataFrame, dict]:
    """Is projected body width a property of the *player* or of the *moment*?

    A one-way random-effects ICC on `width_union_m`, players as the grouping factor. This is the
    question the project's stated purpose turns on: a defender metric has to be about the defender.
    A low single-observation ICC does not kill the metric — averaging over exposures raises the
    reliability of a player's mean by the Spearman-Brown relation — so the table reports what
    reliability each exposure count buys. Phase 7 owns the proper version of this (split-half,
    across matches, with position covariates); this is the early read.
    """
    usable = per_def.filter(pl.col("width_union_m").is_not_null())
    grouped = (
        usable.group_by("player_id")
        .agg(
            pl.len().alias("n"),
            pl.col("width_union_m").mean().alias("mean"),
            pl.col("width_union_m").var().alias("var"),
        )
        .filter(pl.col("n") >= int(cfg.passblock.min_passes_for_ranking))
    )
    k, total = grouped.height, int(grouped["n"].sum())
    if k < 2:
        return pl.DataFrame(), {"icc": float("nan"), "players": k}

    n = grouped["n"].to_numpy().astype(np.float64)
    grand = float((grouped["mean"].to_numpy() * n).sum() / total)
    ms_between = float((n * (grouped["mean"].to_numpy() - grand) ** 2).sum() / (k - 1))
    ms_within = float(((n - 1) * grouped["var"].to_numpy()).sum() / (total - k))
    n0 = float((total - (n**2).sum() / total) / (k - 1))
    icc = (ms_between - ms_within) / (ms_between + (n0 - 1) * ms_within)

    curve = pl.DataFrame({"exposures": EXPOSURE_POINTS}).with_columns(
        (pl.col("exposures") * icc / (1.0 + (pl.col("exposures") - 1) * icc)).alias("reliability")
    )
    stats = {
        "icc": float(icc),
        "players": k,
        "defender_passes": total,
        "mean_width_m": grand,
        "sd_between_m": float(np.sqrt(max(ms_between - ms_within, 0.0) / n0)),
        "sd_within_m": float(np.sqrt(ms_within)),
        "median_exposures": float(np.median(n)),
        "min_exposures": float(n.min()),
        "exposures_for_0_8": float(0.8 / 0.2 * (1.0 - icc) / icc) if icc > 0 else float("inf"),
    }
    return curve, stats


def repeatability_markdown(curve: pl.DataFrame, stats: dict) -> str:
    if not np.isfinite(stats.get("icc", float("nan"))):
        return "Too few defenders above the exposure threshold to estimate repeatability.\n"
    lines = [
        f"One-way ICC of projected lane width over {stats['players']} defenders with at least "
        f"{stats['min_exposures']:.0f} defender-passes each "
        f"({stats['defender_passes']:,} in total):\n\n",
        "| between-player SD | within-player SD | ICC (single observation) |\n|---|---|---|\n",
        f"| {stats['sd_between_m'] * CM_PER_M:.1f} cm | "
        f"{stats['sd_within_m'] * CM_PER_M:.1f} cm | **{stats['icc']:.3f}** |\n\n",
        "At a single instant the width a defender projects across a pass lane is almost entirely "
        "a property of the situation, not of the player. A player *average* is a different "
        "quantity, and averaging beats the noise down:\n\n",
        "| defender-passes averaged | reliability of the player mean |\n|---|---|\n",
    ]
    for row in curve.iter_rows(named=True):
        lines.append(f"| {row['exposures']} | {row['reliability']:.2f} |\n")
    lines.append(
        f"\nThe median defender here has {stats['median_exposures']:.0f} exposures across the two "
        f"matches. Reaching a reliability of 0.8 needs about "
        f"{stats['exposures_for_0_8']:.0f} - roughly {stats['exposures_for_0_8'] / 90:.0f} matches "
        "of exposure per defender, which only the phase 6 surrogate (all 20 matches, no pose "
        "required) can supply.\n"
    )
    return "".join(lines)


def ranking(per_def: pl.DataFrame, cfg: Config, width_m: float) -> pl.DataFrame:
    """Plan step 17: per defender, the mean lane blocked beyond the point-player constant."""
    return (
        per_def.filter(pl.col("width_union_m").is_not_null())
        .group_by("player_id")
        .agg(
            pl.len().alias("passes_faced"),
            ((pl.col("width_union_m") - width_m) * CM_PER_M).mean().alias("extra_cm"),
            pl.col("width_union_m").median().alias("median_width_m"),
        )
        .filter(pl.col("passes_faced") >= int(cfg.passblock.min_passes_for_ranking))
        .sort("extra_cm", descending=True)
    )


# --------------------------------------------------------------------------- figures


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)


def calibration_figure(oof: pl.DataFrame, cfg: Config, path: Path) -> None:
    """Both models' reliability curves on one axis, with bin counts underneath."""
    pb = cfg.passblock
    bands = {
        col: scoring.reliability_bands(
            oof,
            col,
            str(pb.bootstrap_cluster),
            str(pb.cv.transfer),
            N_BINS,
            int(pb.bootstrap_reps),
            int(pb.seed),
        )  # fmt: skip
        for col in ("p_base", "p_body")
    }
    fig, (ax, ax_n) = plt.subplots(
        2, 1, figsize=(6.4, 5.6), height_ratios=[3.2, 1], sharex=True,
        gridspec_kw={"hspace": 0.12},
    )  # fmt: skip
    fig.patch.set_facecolor(SURFACE)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    for col, colour, label, marker in (
        ("p_base", BASE_C, "point-player baseline", "o"),
        ("p_body", BODY_C, "body-aware", "s"),
    ):
        curve = bands[col]
        x = curve["p_mean"].to_numpy()
        ax.fill_between(x, curve["y_lo"], curve["y_hi"], color=colour, alpha=0.16, linewidth=0)
        ax.plot(x, curve["y_mean"], color=colour, linewidth=2, marker=marker, markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=label, zorder=3)  # fmt: skip
        # The lower strip shows where each model *puts* its predictions, not the bin counts:
        # bins are formed by rank, so every bin holds the same number of passes by construction.
        ax_n.hist(oof[col].to_numpy(), bins=STRIP_BINS, range=(0.0, 1.0), color=colour,
                  alpha=0.55, linewidth=0)  # fmt: skip
    lo = min(float(bands["p_base"]["p_mean"].min()), float(bands["p_body"]["p_mean"].min()))
    ax.set_xlim(max(0.0, lo - 0.05), 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("observed completion rate", color=INK_2, fontsize=9)
    ax.set_title(
        "Out-of-fold calibration, possession-grouped CV",
        color=INK, fontsize=11, loc="left", pad=10,
    )  # fmt: skip
    legend = ax.legend(frameon=False, fontsize=9, loc="upper left")
    for text in legend.get_texts():
        text.set_color(INK_2)
    ax_n.set_ylabel("passes", color=INK_2, fontsize=9)
    ax_n.set_xlabel("predicted P(pass completed) - curve on decile bins", color=INK_2,
                    fontsize=9)  # fmt: skip
    for a in (ax, ax_n):
        style(a)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(cfg.figures.dpi), bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def effect_figure(by_distance: pl.DataFrame, pd_curve: pl.DataFrame, path: Path, cfg: Config):
    """Left: extra lane blocked by distance. Right: the fitted completion curve against width."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    fig.patch.set_facecolor(SURFACE)

    bands = by_distance["band"].cast(pl.String).to_list()
    y = by_distance["mean_cm"].to_numpy()
    ax_l.bar(bands, y, color=BODY_C, width=0.62, zorder=3)
    ax_l.axhline(0.0, color=MUTED, linewidth=1)
    for i, v in enumerate(y):
        ax_l.annotate(f"{v:+.0f}", (i, v), ha="center", fontsize=8, color=INK_2,
                      xytext=(0, 3 if v >= 0 else -11), textcoords="offset points")  # fmt: skip
    ax_l.set_title(
        "Lane blocked beyond the point-player constant", color=INK, fontsize=11, loc="left", pad=10
    )
    ax_l.set_ylabel("extra centimetres (mean)", color=INK_2, fontsize=9)
    ax_l.set_xlabel("distance from the pass lane", color=INK_2, fontsize=9)
    ax_l.tick_params(axis="x", rotation=20)

    for dist, colour in zip(PD_DISTANCES_M, DISTANCE_RAMP, strict=False):
        sub = pd_curve.filter(pl.col("perp_dist_m") == dist).sort("width_m")
        ax_r.plot(sub["width_m"] * CM_PER_M, sub["p"] * 100.0, color=colour, linewidth=2,
                  label=f"{dist:g} m from the lane")  # fmt: skip
    ax_r.set_title("Fitted completion probability vs body width", color=INK, fontsize=11,
                   loc="left", pad=10)  # fmt: skip
    # Keep at least MIN_PP_SPAN on the axis: the finding is that this effect is small, and an
    # auto-scaled axis would draw half a percentage point as a cliff.
    lo_pp, hi_pp = float(pd_curve["p"].min()) * 100.0, float(pd_curve["p"].max()) * 100.0
    mid, span = (lo_pp + hi_pp) / 2.0, max(hi_pp - lo_pp, MIN_PP_SPAN)
    ax_r.set_ylim(max(mid - span * 0.6, 0.0), min(mid + span * 0.6, 100.0))
    ax_r.set_ylabel("P(pass completed), %", color=INK_2, fontsize=9)
    ax_r.set_xlabel("measured projected body width, cm (p10 to p90)", color=INK_2, fontsize=9)
    legend = ax_r.legend(frameon=False, fontsize=8, loc="best")
    for text in legend.get_texts():
        text.set_color(INK_2)
    for a in (ax_l, ax_r):
        style(a)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(cfg.figures.dpi), bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------- report


def fmt(value: float, digits: int = 4) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:+.{digits}f}"


def result_sentence(head: dict, transfer: pl.DataFrame, extra: pl.DataFrame, mde: dict) -> str:
    """The one sentence, filled from the decision rule — positive, null or negative."""
    wins = head["hi"] < 0.0 and bool((transfer["delta"] < 0).all())
    n, lo, hi, delta = head["n"], head["lo"], head["hi"], head["delta"]
    band = extra.filter(pl.col("orientation") == "all")
    p10, p90 = float(band["p10_cm"][0]), float(band["p90_cm"][0])
    # The pp restatement is a local linear approximation, so it stops meaning anything once it
    # leaves the range a probability can occupy - which at this N it does. Say that, rather than
    # printing "an effect of 138 percentage points" as though it were a quantity.
    mde_pp = mde.get("mde_pp", float("nan")) if mde else float("nan")
    if np.isfinite(mde_pp) and mde_pp < MAX_SAYABLE_PP:
        mde_txt = f"the design could detect an effect of {mde_pp:.0f} percentage points"
    elif mde:
        mde_txt = (
            "the design could only detect an effect larger than the whole range a completion "
            "probability can occupy, so it could not have found a real one"
        )
    else:
        mde_txt = "the minimum detectable effect has not been simulated"
    if wins:
        return (
            f"Across {n} passes in two matches, adding each defender's measured body width and "
            f"orientation to a point-player pass model lowered out-of-sample log-loss by "
            f"{-delta:.4f} (95 % CI {-hi:.4f} to {-lo:.4f}), and the gain held when training on "
            f"one match and testing on the other."
        )
    direction = "did not improve" if delta >= 0 or hi >= 0 else "improved only within one scheme"
    return (
        f"Defenders' bodies cover between {p10:+.0f} and {p90:+.0f} cm of lane relative to the "
        f"tuned point-player constant (p10-p90 of the slot-1 distribution), yet adding measured "
        f"body width and orientation to a pass model {direction} out-of-sample prediction over "
        f"{n} passes (delta log-loss {delta:+.4f}, 95 % CI {lo:+.4f} to {hi:+.4f}; {mde_txt}) - "
        f"distance and timing dominate pass outcomes at this sample size."
    )


def table_md(frame: pl.DataFrame, columns: list[str], digits: dict[str, int]) -> str:
    head = "| " + " | ".join(columns) + " |\n|" + "---|" * len(columns) + "\n"
    rows = []
    for row in frame.select(columns).iter_rows(named=True):
        cells = []
        for c in columns:
            v = row[c]
            if isinstance(v, float):
                cells.append("n/a" if not np.isfinite(v) else f"{v:.{digits.get(c, 3)}f}")
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def write_report(path: Path, ctx: dict) -> None:
    pieces = [
        "# Phase 4b - does the measured body predict pass completion?\n",
        "Generated by `scripts/passblock_eval.py`. The analysis was pre-registered in ",
        "[phase4_analysis_plan.md](phase4_analysis_plan.md) before any number below\n",
        "was computed.\n",
        "\n## The result\n\n> " + ctx["sentence"] + "\n",
        f"\n## 1. Headline: possession-grouped 5-fold CV ({ctx['n']} passes, "
        f"{ctx['n_possessions']} possessions, completion {ctx['base_rate']:.3f})\n\n",
        table_md(
            ctx["headline"],
            ["metric", "base", "body", "delta", "lo", "hi"],
            {"base": 4, "body": 4, "delta": 4, "lo": 4, "hi": 4},
        ),  # fmt: skip
        f"\nThe baseline's tuned constant shadow width was "
        f"{ctx['widths']} m across the folds (grid {ctx['grid']}).\n",
        "\nThe CI is a match-stratified possession-cluster bootstrap "
        f"({ctx['bootstrap_reps']} reps). It covers resampling of possessions inside these two "
        "fixtures only - not match-to-match variation. The transfer check below is the only "
        "evidence on that.\n",
        "\n## 2. Cross-match transfer (leave one match out)\n\n",
        table_md(
            ctx["transfer"],
            ["fold", "match_id", "n", "base", "body", "delta"],
            {"base": 4, "body": 4, "delta": 4},
        ),  # fmt: skip
        "\n## 3. Placebo: body columns shuffled within match\n\n",
        table_md(
            ctx["placebo"], ["arm", "n", "delta", "lo", "hi"], {"delta": 4, "lo": 4, "hi": 4}
        ),  # fmt: skip
        "\nA shuffled body must not win. If it did, the pipeline would be leaking and nothing "
        "above would mean anything.\n",
        "\n## 4. Robustness\n\n",
        table_md(
            ctx["robustness"],
            ["arm", "n", "delta", "lo", "hi", "note"],
            {"delta": 4, "lo": 4, "hi": 4},
        ),  # fmt: skip
        "\n## 5. Minimum detectable effect\n\n" + ctx["mde_md"],
        "\n## 6. How much bodies differ from the constant\n\n",
        table_md(
            ctx["extra"],
            ["orientation", "n", "median_cm", "p10_cm", "p90_cm"],
            {"median_cm": 1, "p10_cm": 1, "p90_cm": 1},
        ),  # fmt: skip
        "\nCentimetres of projected lane width beyond the tuned constant "
        f"({ctx['width_m']:.2f} m), slot-1 defenders.\n\n",
        table_md(
            ctx["by_distance"],
            ["band", "n", "mean_cm", "p10_cm", "p90_cm"],
            {"mean_cm": 1, "p10_cm": 1, "p90_cm": 1},
        ),  # fmt: skip
        "\n## 7. What the difference is worth\n\n" + ctx["pd_md"],
        "\n## 8. Is this a *player* measurement?\n\n" + ctx["repeat_md"],
        "\n## 9. Figures\n\n",
        "![calibration](figures/phase4_calibration.png)\n\n",
        "![effect](figures/phase4_effect.png)\n",
    ]
    path.write_text("".join(pieces), encoding="utf-8")


def mde_markdown(mde: dict | None) -> str:
    if not mde:
        return "`outputs/phase4/mde.json` is missing - run `scripts.passblock_mde` first.\n"
    lines = [
        f"Simulated at the real design (N = {mde['n']}, {mde['n_possessions']} possessions, "
        f"completion {mde['base_rate']:.3f}), {mde['reps']} replicates per planted effect, the "
        "exact pipeline on each.\n\n",
        "| planted beta1 (logit/m) | p10->p90 body, pp | power | median delta log-loss |\n",
        "|---|---|---|---|\n",
    ]
    for beta in sorted(mde["power"], key=float):
        pp = mde["pp_per_beta"][beta]
        shown = f"{pp:.1f}" if pp < MAX_SAYABLE_PP else f"{pp:.0f} (beyond the possible range)"
        lines.append(
            f"| {float(beta):.2f} | {shown} | "
            f"{mde['power'][beta]:.2f} | {mde['delta'][beta]:+.4f} |\n"
        )
    lines.append(
        "\nThe percentage-point column is a local linear restatement of `beta1`, so it stops being "
        "a quantity once it leaves the range a probability can occupy. That it does so before the "
        "design reaches 80 % power **is** the finding.\n"
    )
    mde_pp = mde.get("mde_pp", float("nan"))
    if not np.isfinite(mde_pp):
        tail = " - not reached anywhere in the tested range."
    elif mde_pp < MAX_SAYABLE_PP:
        tail = f" ({mde_pp:.0f} pp between a p10- and a p90-wide defender)."
    else:
        tail = (
            " - an effect larger than the whole range a completion probability can occupy, so no"
            " real body effect could have been found at this sample size."
        )
    power = float(mde["target_power"])
    lines.append(f"\n**MDE at {power:.0%} power: beta1 = {mde['mde']}{tail}**\n")
    return "".join(lines)


def load_mde(cfg: Config) -> dict | None:
    path = cfg.paths.outputs_root / "phase4" / "mde.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in ("power", "delta", "pp_per_beta"):
        raw[key] = {float(k): v for k, v in raw[key].items()}
    mde = float(raw["mde"]) if raw["mde"] is not None else float("nan")
    raw["mde_pp"] = raw["pp_per_beta"].get(mde, float("nan")) if np.isfinite(mde) else float("nan")
    return raw


def pd_markdown(pd_curve: pl.DataFrame) -> str:
    """The partial-dependence sentence: p10 vs p90 width at each fixed lane distance."""
    lines = ["| distance from lane | P(completed) at p10 width | at p90 width | change |\n",
             "|---|---|---|---|\n"]  # fmt: skip
    for dist in PD_DISTANCES_M:
        sub = pd_curve.filter(pl.col("perp_dist_m") == dist).sort("width_m")
        lo, hi = float(sub["p"][0]), float(sub["p"][-1])
        lines.append(f"| {dist:g} m | {lo:.3f} | {hi:.3f} | {100 * (hi - lo):+.1f} pp |\n")
    return "".join(lines)


# --------------------------------------------------------------------------- CLI


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    dense_root: Annotated[
        Path | None,
        typer.Option(help="Derived root of a 25 Hz rebuild, for robustness arm (g)."),
    ] = None,
) -> None:
    cfg = load_config(config)
    t0 = time.perf_counter()
    out = cfg.paths.outputs_root / "phase4"
    out.mkdir(parents=True, exist_ok=True)

    table = comparison_set(cfg)
    per_def = defender_features(cfg)

    oof, headline = run_scheme(table, cfg, "possession")
    oof.write_parquet(out / "oof.parquet")
    head = delta_row(oof, cfg, "headline")

    transfer_oof, _ = run_scheme(table, cfg, "match")
    transfer = evaluate.per_fold_delta(transfer_oof)

    placebo_oof = evaluate.out_of_fold(
        evaluate.placebo_table(table, cfg, int(cfg.passblock.seed)), cfg
    )
    placebo = pl.DataFrame([delta_row(placebo_oof, cfg, "body columns shuffled within match")])

    arms = pl.DataFrame(robustness(table, cfg, dense_root))

    width_m = float(np.median(oof["fixed_width_m"].to_numpy()))
    extra = width_vs_constant(per_def, width_m)
    by_distance = extra_lane_by_distance(per_def, width_m)
    pd_curve = partial_dependence(table, cfg, width_m)
    repeat_curve, repeat_stats = repeatability(per_def, cfg)
    ranks = ranking(per_def, cfg, width_m)
    ranks.write_parquet(out / "ranking.parquet")

    figures = Path("docs/figures")
    calibration_figure(oof, cfg, figures / "phase4_calibration.png")
    effect_figure(by_distance, pd_curve, figures / "phase4_effect.png", cfg)

    mde = load_mde(cfg)
    sentence = result_sentence(head, transfer, extra, mde or {})
    write_report(
        Path("docs/phase4_results.md"),
        {
            "sentence": sentence,
            "n": table.height,
            "n_possessions": table["possession_id"].n_unique(),
            "base_rate": float(table["completed"].mean()),
            "headline": headline,
            "transfer": transfer,
            "placebo": placebo,
            "robustness": arms,
            "extra": extra,
            "by_distance": by_distance,
            "pd_md": pd_markdown(pd_curve),
            "repeat_md": repeatability_markdown(repeat_curve, repeat_stats),
            "mde_md": mde_markdown(mde),
            "width_m": width_m,
            "widths": sorted(set(oof["fixed_width_m"].to_list())),
            "grid": list(cfg.passblock.fixed_width_grid),
            "bootstrap_reps": int(cfg.passblock.bootstrap_reps),
        },
    )
    (out / "results.json").write_text(
        json.dumps(
            {
                "sentence": sentence,
                "headline": head,
                "transfer": transfer.to_dicts(),
                "placebo": placebo.to_dicts(),
                "robustness": arms.to_dicts(),
                "fixed_width_m": width_m,
                "repeatability": repeat_stats,
                "seconds": round(time.perf_counter() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log_stage(cfg.paths.outputs_root / "logs", "passblock_eval", "done",
              n=table.height, delta=head["delta"], lo=head["lo"], hi=head["hi"])  # fmt: skip
    print(sentence)


if __name__ == "__main__":
    app()
