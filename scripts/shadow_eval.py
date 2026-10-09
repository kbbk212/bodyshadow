"""Phase 7b: the defender shadow, evaluated exactly as pre-registered.

    uv run python -m scripts.shadow_eval --config configs/paths.yaml

Runs `docs/phase7b_analysis_plan.md`: H1 trait (across-match split-half of `rate_dot`, also with
position removed), H2 undercount (measured body vs dot, pose matches, possession-cluster
bootstrap), H3 pass choice (conditional logit, match-cluster bootstrap), H4 ranking, the secondary
arms, ICC, positions and the team level. Writes `docs/phase7b_results.md`,
`docs/figures/phase7b_{shadow,choice}.png` and `outputs/phase7b/`.

Needs `build_cover_shadow` (and, for the arms, its `--instant` / `--origin` runs) and Phase 6b's
`surrogate_pred` (the habit width).
"""

import json
from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import typer  # noqa: E402
from scipy.stats import kruskal, spearmanr  # noqa: E402

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.metrics import icc  # noqa: E402
from bodyshadow.metrics import reliability as R  # noqa: E402
from bodyshadow.metrics.scoring import cluster_bootstrap_ratio  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.shadow import choice, cover  # noqa: E402
from scripts.build_cover_shadow import funnel_dir  # noqa: E402
from scripts.validate import (  # noqa: E402  # noqa: E402
    INK,
    INK_2,
    LEAGUE_C,
    MUTED,
    POSE_C,
    SURFACE,
    match_order,
    md,
    style,
)

app = typer.Typer(add_completion=False)
OUT_DIR = Path("outputs/phase7b")
FIG_DIR = Path("docs/figures")
REPORT = Path("docs/phase7b_results.md")
POSSESSION_STRIDE = 1_000_000
LADDER = {
    (True, True, True): "positive",
    (True, True, False): "partial: a stable trait that a point-player model undercounts, "
    "not shown to deter passes",
    (True, False, None): "partial: a stable trait measurable from tracking; the body does not "
    "change it measurably",
    (False, None, None): "negative: not shown to be a stable trait",
}
ARM_STAGES = {
    "pass_moment": "pass_moment",
    "every_5hz": "every_5hz",
    "origin_carrier": "carrier",
}


# --------------------------------------------------------------------------- data


def load(cfg: Config, suffix: str = "") -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame] | None:
    root = cfg.paths.derived_root
    names = [f"cover_lanes{suffix}", f"cover_shadow{suffix}", f"cover_exposure{suffix}"]
    if not all((Path(root) / n).is_dir() for n in names):
        return None
    return tuple(scan(root, n).collect(engine="streaming") for n in names)  # type: ignore[return-value]


def habits(cfg: Config) -> pl.DataFrame:
    """Per `(match, player)`: mean `width_hat` over covered defender-frames (Phase 6b/7)."""
    return (
        scan(cfg.paths.derived_root, "surrogate_pred")
        .filter(pl.col("usable"))
        .group_by("match_id", "player_id")
        .agg(pl.col("width_hat").mean().alias("width_hat_mean"), pl.len().alias("covered_frames"))
        .collect(engine="streaming")
    )


def positions_table(cfg: Config) -> pl.DataFrame:
    return (
        scan(cfg.paths.parquet_root, "players")
        .select("player_id", pl.col("position_group").cast(pl.String))
        .unique("player_id")
        .collect()
    )


def widths(cfg: Config) -> dict[str, pl.Expr | float]:
    sh = cfg.shadow
    return {
        "dot": float(sh.dot_width_m),
        "dot50": float(sh.dot_width_arm_m),
        "habit": pl.col("width_habit_m"),
        "measured": pl.col("width_measured_m"),
        "full": pl.col("width_full_m"),
        "canonical": pl.col("width_canonical_m"),
    }


def lane_flags(lanes: pl.DataFrame, shadow: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """`lanes` plus `closed_<v>` (closed by at least one credited defender) for each width."""
    r = float(cfg.shadow.ball_radius_m)
    s = (
        shadow.filter(pl.col("defender_detected"))
        if cfg.shadow.require_detected.defender
        else shadow
    )
    aggs = []
    for name, w in widths(cfg).items():
        width = w if isinstance(w, pl.Expr) else pl.lit(w)
        aggs.append(
            cover.closed(pl.col("perp_dist_m"), width, r)
            .fill_null(False)
            .any()
            .alias(f"closed_{name}")
        )
    aggs.append(pl.col("width_measured_m").is_null().any().alias("any_unmeasured"))
    flags = s.group_by("match_id", "instant_id", "receiver_id").agg(aggs)
    out = lanes.join(flags, on=["match_id", "instant_id", "receiver_id"], how="left")
    return out.with_columns(
        pl.col([f"closed_{n}" for n in widths(cfg)]).fill_null(False),
        pl.col("any_unmeasured").fill_null(False),
    )


def with_habit(shadow: pl.DataFrame, hab: pl.DataFrame, c: float) -> pl.DataFrame:
    return shadow.join(cover.habit_widths(hab, c), on=["match_id", "player_id"], how="left")


def units(ppm: pl.DataFrame, value: str, order: dict[int, int]) -> pl.DataFrame:
    return ppm.filter(pl.col("qualifies")).select(
        "player_id",
        pl.col("match_id").replace_strict(order, return_dtype=pl.Int64).alias("order"),
        pl.col(value).cast(pl.Float64).alias("value"),
        pl.col("possessions_faced").cast(pl.Float64).alias("weight"),
    )


def position_removed(ppm: pl.DataFrame, value: str, pos: pl.DataFrame) -> pl.DataFrame:
    """`value` minus its position group's possession-weighted mean (Phase 7 deviation D1)."""
    q = ppm.filter(pl.col("qualifies")).join(pos, on="player_id", how="inner")
    w = pl.col("possessions_faced")
    centre = (pl.col(value) * w).sum().over("position_group") / w.sum().over("position_group")
    return q.with_columns((pl.col(value) - centre).alias(f"{value}_resid"))


def reliability_of(cfg: Config, ppm: pl.DataFrame, value: str, order: dict) -> dict:
    v = cfg.validation
    return R.reliability(
        units(ppm, value, order),
        0.0,
        int(v.bootstrap_reps),
        int(v.random_halvings),
        int(cfg.shadow.seed),
        int(v.min_matches_per_player),
    )


def slim(rel: dict) -> dict:
    return {k: v for k, v in rel.items() if k != "random_all"}


# --------------------------------------------------------------------------- tests


def h1(cfg: Config, ppm: pl.DataFrame, pos: pl.DataFrame, order: dict) -> dict:
    out = {}
    for m in ("dot", "habit"):
        out[m] = slim(reliability_of(cfg, ppm, f"rate_{m}", order))
        resid = position_removed(ppm.drop_nulls(f"rate_{m}"), f"rate_{m}", pos)
        out[f"{m}_posrem"] = slim(reliability_of(cfg, resid, f"rate_{m}_resid", order))
    out["passes"] = bool(out["dot"]["r_full_lo"] > 0 and out["dot_posrem"]["r_full_lo"] > 0)
    return out


def clusters(rows: pl.DataFrame) -> pl.DataFrame:
    """Unique possession clusters across matches; an instant without a phase is its own cluster."""
    poss = pl.col("match_id").cast(pl.Int64) * POSSESSION_STRIDE + pl.col("possession_id")
    alone = -(pl.col("match_id").cast(pl.Int64) * POSSESSION_STRIDE + pl.col("instant_id") + 1)
    return rows.with_columns(
        pl.when(pl.col("possession_id") >= 0).then(poss).otherwise(alone).alias("cluster")
    )


def h2(cfg: Config, lanes: pl.DataFrame, shadow: pl.DataFrame, exposure: pl.DataFrame) -> dict:
    sh = cfg.shadow
    r = float(sh.ball_radius_m)
    pose = [int(m) for m in cfg.data.pose_match_ids]
    rows = (
        shadow.filter(pl.col("match_id").is_in(pose) & pl.col("defender_detected"))
        .join(
            lanes.select("match_id", "instant_id", "receiver_id", "possession_id", "lane_m"),
            on=["match_id", "instant_id", "receiver_id"],
        )
        .join(
            exposure.select("match_id", "instant_id", "player_id", "dist_ball_m"),
            on=["match_id", "instant_id", "player_id"],
            how="left",
        )
    )
    rows = clusters(rows).with_columns(
        *[
            cover.closed(pl.col("perp_dist_m"), w if isinstance(w, pl.Expr) else pl.lit(w), r)
            .cast(pl.Int32)
            .alias(f"c_{n}")
            for n, w in widths(cfg).items()
            if n != "habit"
        ],
        pl.col("width_measured_m").is_not_null().alias("usable"),
    )
    edges = [float(b) for b in sh.distance_bands_m] + [float("inf")]
    labels = [f"{edges[i]:g}-{edges[i + 1]:g} m" for i in range(len(edges) - 1)]
    labels[-1] = f"{edges[-2]:g}+ m"
    band = pl.lit(None, pl.String)
    for i in range(len(edges) - 1):  # ascending, so the outermost test is the highest edge
        band = pl.when(pl.col("dist_ball_m") >= edges[i]).then(pl.lit(labels[i])).otherwise(band)
    rows = rows.with_columns(band.alias("band"))
    reps, seed = int(sh.ratio_bootstrap_reps), int(sh.seed)
    usable = rows.filter(pl.col("usable"))

    def ratio(frame: pl.DataFrame, num: str, den: str) -> dict:
        p, lo, hi = cluster_bootstrap_ratio(frame, num, den, "cluster", "match_id", reps, seed)
        return {
            "R": p,
            "lo": lo,
            "hi": hi,
            "num": int(frame[num].sum()),
            "den": int(frame[den].sum()),
            "rows": frame.height,
            "possessions": frame["cluster"].n_unique(),
        }

    out = {
        "measured_vs_dot": ratio(usable, "c_measured", "c_dot"),
        "canonical_vs_dot": ratio(usable.drop_nulls("width_canonical_m"), "c_canonical", "c_dot"),
        "measured_vs_canonical": ratio(
            usable.drop_nulls("width_canonical_m"), "c_measured", "c_canonical"
        ),
        "full_vs_dot": ratio(usable.drop_nulls("width_full_m"), "c_full", "c_dot"),
        "measured_vs_dot50": ratio(usable, "c_measured", "c_dot50"),
    }
    out["by_band"] = {
        lab: ratio(usable.filter(pl.col("band") == lab), "c_measured", "c_dot")
        for lab in labels
        if usable.filter(pl.col("band") == lab)["c_dot"].sum() > 0
    }
    out["usable_by_band"] = (
        rows.group_by("band")
        .agg(pl.len().alias("rows"), pl.col("usable").mean().alias("usable"))
        .sort("band")
        .to_dicts()
    )
    out["inclusion"] = (
        rows.group_by("usable")
        .agg(
            pl.len().alias("rows"),
            pl.col("perp_dist_m").median().alias("median_perp_m"),
            pl.col("dist_ball_m").median().alias("median_dist_ball_m"),
            pl.col("lane_m").median().alias("median_lane_m"),
            pl.col("c_dot").mean().alias("dot_closed_share"),
        )
        .sort("usable")
        .to_dicts()
    )
    out["median_width_measured_m"] = float(usable["width_measured_m"].median())
    out["median_width_canonical_m"] = float(usable["width_canonical_m"].median())
    m = out["measured_vs_dot"]
    out["passes"] = bool(m["lo"] > 1.0)
    out["X_pct"] = int(round((m["R"] - 1.0) * 100 / 5.0) * 5)
    return out


def choice_fit(
    cfg: Config,
    flagged: pl.DataFrame,
    flag: str,
    extra: list[str] | None = None,
    boot: bool = True,
) -> dict:
    sh = cfg.shadow
    covs = [*(str(c) for c in sh.choice_covariates), *(extra or [])]
    table, counts = choice.choice_table(flagged, flag)
    if table.height == 0:
        return {"counts": counts}
    # an arm can make a covariate constant (detected receivers only): it is not identified there
    col = {"receiver_detected": "receiver_detected_f"}
    dropped = [c for c in covs if table[col.get(c, c)].n_unique() < 2]
    covs = [c for c in covs if c not in dropped]
    fit = choice.fit_choice(table, covs)
    out = {
        "dropped_constant": dropped,
        "counts": counts,
        "fit": fit,
        "raw": choice.raw_rates(table).to_dicts(),
    }
    if boot:
        b = choice.bootstrap_choice(
            table, covs, "match_id", int(sh.choice_bootstrap_reps), int(sh.seed)
        )
        out["boot"] = b
        out["fallback_needed"] = bool(b["failures"] > 0.05 * b["reps"])
    return out


def h3(cfg: Config, flagged: pl.DataFrame) -> dict:
    sh = cfg.shadow
    pose = [int(m) for m in cfg.data.pose_match_ids]
    league = choice_fit(cfg, flagged, "closed_dot")
    out = {"league": league}
    out["passes"] = bool(league["boot"]["hi_shadowed"] < 0) if "boot" in league else False
    # pose matches, descriptive: only sets where every credited lane defender has a measured body
    measured_sets = (
        flagged.filter(pl.col("match_id").is_in(pose))
        .with_columns(
            pl.col("any_unmeasured").any().over("match_id", "instant_id").alias("_set_unmeasured")
        )
        .filter(~pl.col("_set_unmeasured"))
    )
    out["pose_measured"] = choice_fit(cfg, measured_sets, "closed_measured", boot=False)
    out["pose_dot_same_sets"] = choice_fit(cfg, measured_sets, "closed_dot", boot=False)
    both = measured_sets.with_columns(pl.col("closed_measured").cast(pl.Float64).alias("cm_f"))
    out["pose_both"] = choice_fit(cfg, both, "closed_dot", extra=["cm_f"], boot=False)
    out["disagreeing_lanes"] = int(
        measured_sets.filter(pl.col("closed_dot") != pl.col("closed_measured")).height
    )
    del sh
    return out


def h4(ppm: pl.DataFrame, cfg: Config) -> dict:
    pose = [int(m) for m in cfg.data.pose_match_ids]
    q = ppm.filter(pl.col("qualifies"))
    p = q.filter(pl.col("match_id").is_in(pose))

    def rho(df: pl.DataFrame, a: str, b: str) -> dict:
        d = df.drop_nulls([a, b])
        if d.height < 3:
            return {"rho": float("nan"), "n": d.height}
        return {"rho": float(spearmanr(d[a], d[b]).statistic), "n": d.height}

    return {
        "measured_vs_dot": rho(p, "rate_measured", "rate_dot"),
        "measured_vs_dot_same_rows": rho(p, "rate_measured", "rate_dot_judged"),
        "measured_vs_canonical": rho(p, "rate_measured", "rate_canonical"),
        "habit_vs_dot": rho(q, "rate_habit", "rate_dot"),
    }


def iccs(cfg: Config, ppm: pl.DataFrame) -> dict:
    v = cfg.validation
    out = {}
    for m in ("dot", "habit"):
        t = (
            ppm.filter(pl.col("qualifies"))
            .select("player_id", "team_id", pl.col(f"rate_{m}").cast(pl.Float64).alias("value"))
            .drop_nulls()
        )
        res = icc.icc_mixed(t)
        if res["method"] == "mixedlm":
            res |= icc.bootstrap_icc(t, int(v.icc_bootstrap_reps), int(cfg.shadow.seed))
        out[m] = res
    return out


def player_means(ppm: pl.DataFrame, pos: pl.DataFrame) -> pl.DataFrame:
    q = ppm.filter(pl.col("qualifies"))
    w = pl.col("possessions_faced")
    return (
        q.group_by("player_id")
        .agg(
            *[
                (
                    (pl.col(f"rate_{m}") * w).sum()
                    / w.filter(pl.col(f"rate_{m}").is_not_null()).sum()
                ).alias(f"rate_{m}")
                for m in ("dot", "habit")
            ],
            pl.len().alias("matches"),
            w.sum().alias("possessions_faced"),
        )
        .join(pos, on="player_id", how="left")
        .drop_nulls("position_group")
    )


def positions(means: pl.DataFrame, ppm: pl.DataFrame, pos: pl.DataFrame) -> dict:
    out = {}
    for m in ("dot", "habit"):
        samples = [
            g[f"rate_{m}"].drop_nulls().to_numpy() for _, g in means.group_by("position_group")
        ]
        samples = [s for s in samples if s.size >= 2]
        n, k = sum(s.size for s in samples), len(samples)
        h, p = kruskal(*samples) if k >= 2 else (np.nan, np.nan)
        out[m] = {
            "H": float(h),
            "p": float(p),
            "n": n,
            "groups": k,
            "eps2": float((h - k + 1) / (n - k)) if n > k else float("nan"),
        }
    out["by_group"] = (
        means.group_by("position_group")
        .agg(
            pl.len().alias("players"),
            pl.col("rate_dot").median().alias("median_rate_dot"),
            pl.col("rate_habit").median().alias("median_rate_habit"),
        )
        .join(
            ppm.join(pos, on="player_id")
            .group_by("position_group")
            .agg(
                pl.col("possessions_faced").median().alias("median_possessions_faced"),
                pl.col("qualifies").mean().alias("share_qualifying"),
            ),
            on="position_group",
        )
        .sort("median_rate_dot", descending=True)
        .to_dicts()
    )
    return out


def team_level(cfg: Config, ppm: pl.DataFrame, lanes: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    """Team mean `rate_dot` per team-match vs opponent final-third entries per possession and
    shots conceded per 90 defensive minutes. Outcome fields are read here only, descriptively."""
    pq, root = cfg.paths.parquet_root, cfg.paths.derived_root
    hz = float(cfg.stream.subsample_hz)
    w = pl.col("possessions_faced")
    team = ppm.group_by("match_id", "team_id").agg(
        ((pl.col("rate_dot") * w).sum() / w.sum()).alias("team_rate_dot")
    )
    meta = (
        scan(pq, "match_meta")
        .select("match_id", "home_team_id", "away_team_id", "pitch_length_m")
        .collect()
    )
    opp = (
        pl.when(pl.col("att") == pl.col("home_team_id"))
        .then(pl.col("away_team_id"))
        .otherwise(pl.col("home_team_id"))
    )
    ev = (
        scan(pq, "events")
        .filter(pl.col("event_type").cast(pl.String) == "player_possession")
        .select(
            "match_id",
            pl.col("team_id").alias("att"),
            pl.col("end_type").cast(pl.String),
            pl.col("pass_outcome").cast(pl.String),
            "x_end_cm",
        )
        .collect()
        .join(meta, on="match_id")
        .with_columns(opp.alias("team_id"))
    )
    final_third = (
        (pl.col("end_type") == "pass")
        & (pl.col("pass_outcome") == "successful")
        & (pl.col("x_end_cm").cast(pl.Float32) / 100 > pl.col("pitch_length_m") / 6)
    )
    conceded = ev.group_by("match_id", "team_id").agg(
        final_third.sum().alias("final_third_passes"),
        (pl.col("end_type") == "shot").sum().alias("shots"),
    )
    faced = (
        lanes.select("match_id", "instant_id", "attacking_team_id")
        .unique()
        .join(meta, on="match_id")
        .with_columns(pl.col("attacking_team_id").alias("att"))
        .with_columns(opp.alias("team_id"))
        .group_by("match_id", "team_id")
        .agg(pl.len().alias("possessions"))
    )
    def_s = (
        scan(root, "frame_labels")
        .filter(pl.col("defending_team_id").is_not_null())
        .group_by("match_id", pl.col("defending_team_id").alias("team_id"))
        .agg((pl.len() / hz).alias("def_s"))
        .collect()
    )
    t = (
        team.join(conceded, on=["match_id", "team_id"], how="left")
        .join(faced, on=["match_id", "team_id"], how="left")
        .join(def_s, on=["match_id", "team_id"], how="left")
        .with_columns(
            (pl.col("final_third_passes") / pl.col("possessions")).alias("final_third_per_poss"),
            (pl.col("shots") / pl.col("def_s") * 5400).alias("shots_per90"),
        )
    )
    reps = int(cfg.validation.bootstrap_reps)
    rng = np.random.default_rng(int(cfg.shadow.seed))
    teams = np.array(sorted(t["team_id"].unique().to_list()))
    out = {}
    for y in ("final_third_per_poss", "shots_per90"):
        d = t.drop_nulls(["team_rate_dot", y])
        rho = float(spearmanr(d["team_rate_dot"], d[y]).statistic)
        boots = []
        for _ in range(reps):
            pick = rng.choice(teams, teams.size, replace=True)
            b = pl.concat([d.filter(pl.col("team_id") == tm) for tm in pick])
            if b.height > 3:
                boots.append(spearmanr(b["team_rate_dot"], b[y]).statistic)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        out[f"team_rate_dot vs {y}"] = {"rho": rho, "lo": float(lo), "hi": float(hi), "n": d.height}
    return out, t


# --------------------------------------------------------------------------- arms


def xthreat_lookup(cfg: Config, match_ids: list[int]) -> pl.DataFrame:
    """Mean provider `xthreat` of listed passing options in `shadow.xthreat_bin_m` bins of the
    option's (attack-normalised) location. Descriptive arm only: the list is selected (§2)."""
    b = float(cfg.shadow.xthreat_bin_m)
    frames = []
    for mid in match_ids:
        path = cfg.paths.raw_root / "matches" / str(mid) / f"{mid}_dynamic_events.csv"
        frames.append(
            pl.read_csv(
                path, columns=["event_type", "x_start", "y_start", "xthreat"], infer_schema_length=0
            )
            .filter(pl.col("event_type") == "passing_option")
            .select(
                pl.col("x_start").cast(pl.Float32),
                pl.col("y_start").cast(pl.Float32),
                pl.col("xthreat").cast(pl.Float32),
            )
            .drop_nulls()
        )
    df = pl.concat(frames)
    return df.group_by(
        (pl.col("x_start") / b).floor().cast(pl.Int32).alias("bx"),
        (pl.col("y_start") / b).floor().cast(pl.Int32).alias("by"),
    ).agg(pl.col("xthreat").mean().alias("xt"), pl.len().alias("n"))


def threat_weighted(cfg: Config, lanes, shadow, exposure, order) -> dict:
    b = float(cfg.shadow.xthreat_bin_m)
    look = xthreat_lookup(cfg, sorted(lanes["match_id"].unique().to_list()))
    lw = lanes.select(
        "match_id",
        "instant_id",
        "receiver_id",
        (pl.col("receiver_x_m") / b).floor().cast(pl.Int32).alias("bx"),
        (pl.col("receiver_y_m") / b).floor().cast(pl.Int32).alias("by"),
    ).join(look.select("bx", "by", "xt"), on=["bx", "by"], how="left")
    s = shadow.join(
        lw.select("match_id", "instant_id", "receiver_id", "xt"),
        on=["match_id", "instant_id", "receiver_id"],
        how="left",
    )
    r = float(cfg.shadow.ball_radius_m)
    s = s.with_columns(
        (
            cover.closed(pl.col("perp_dist_m"), float(cfg.shadow.dot_width_m), r).cast(pl.Float32)
            * pl.col("xt").fill_null(0.0)
        ).alias("xt_closed"),
    )
    ppm = cover.per_player_match(s, exposure, {"dot": float(cfg.shadow.dot_width_m)}, cfg)
    det = (
        s.filter(pl.col("defender_detected"))
        .group_by("match_id", "player_id")
        .agg(pl.col("xt_closed").sum().alias("xt_sum"))
    )
    ppm = ppm.join(det, on=["match_id", "player_id"], how="left").with_columns(
        (pl.col("xt_sum").fill_null(0.0) / pl.col("possessions_faced")).alias("rate_xt")
    )
    rel = slim(reliability_of(cfg, ppm, "rate_xt", order))
    q = ppm.filter(pl.col("qualifies")).drop_nulls(["rate_xt", "rate_dot"])
    return {
        "rel": rel,
        "rho_vs_dot": float(spearmanr(q["rate_xt"], q["rate_dot"]).statistic),
        "lanes_with_xt": float(lw["xt"].is_not_null().mean()),
        "bins": look.height,
    }


def arm_summary(cfg: Config, data, order: dict, per_second: bool = False) -> dict:
    lanes, shadow, exposure = data
    ppm = cover.per_player_match(shadow, exposure, {"dot": float(cfg.shadow.dot_width_m)}, cfg)
    if per_second:  # every 5 Hz instant stands for 1 / 5 s
        ppm = ppm.with_columns((pl.col("rate_dot") * 5.0).alias("rate_dot"))
    flagged = lane_flags(
        lanes,
        shadow.with_columns(*[pl.lit(None, pl.Float32).alias(c) for c in ("width_habit_m",)]),
        cfg,
    )
    ch = choice_fit(cfg, flagged, "closed_dot", boot=False)
    return {
        "rel": slim(reliability_of(cfg, ppm, "rate_dot", order)),
        "beta": ch.get("fit", {}).get("beta_shadowed", float("nan")),
        "se": ch.get("fit", {}).get("se_shadowed", float("nan")),
        "sets": ch["counts"].get("sets_kept", 0),
        "median_rate_dot": float(ppm.filter(pl.col("qualifies"))["rate_dot"].median()),
        "player_matches": int(ppm["qualifies"].sum()),
    }


def arms(cfg, lanes, shadow, exposure, flagged, order) -> dict:
    out: dict = {}
    w = {"dot": float(cfg.shadow.dot_width_m), "dot50": float(cfg.shadow.dot_width_arm_m)}
    ppm = cover.per_player_match(shadow, exposure, w, cfg)
    out["dot50"] = {
        "rel": slim(reliability_of(cfg, ppm, "rate_dot50", order)),
        "choice": choice_fit(cfg, flagged, "closed_dot50", boot=False).get("fit"),
    }
    loose = cover.per_player_match(shadow, exposure, w, cfg, require_detected=False)
    out["undetected_defenders"] = {
        "rel": slim(reliability_of(cfg, loose, "rate_dot", order)),
        "player_matches": int(loose["qualifies"].sum()),
    }
    det_lanes = lanes.filter(pl.col("receiver_detected"))
    keys = det_lanes.select("match_id", "instant_id", "receiver_id")
    det_ppm = cover.per_player_match(shadow.join(keys, on=list(keys.columns)), exposure, w, cfg)
    out["receiver_detected"] = {
        "rel": slim(reliability_of(cfg, det_ppm, "rate_dot", order)),
        "choice": choice_fit(
            cfg, flagged.filter(pl.col("receiver_detected")), "closed_dot", boot=False
        ).get("fit"),
    }
    out["threat_weighted"] = threat_weighted(cfg, lanes, shadow, exposure, order)
    for name, suffix in ARM_STAGES.items():
        data = load(cfg, f"_{suffix}")
        out[name] = (
            arm_summary(cfg, data, order, per_second=name == "every_5hz")
            if data is not None
            else {"not_run": True}
        )
    return out


# --------------------------------------------------------------------------- figures


def shadow_figure(means: pl.DataFrame, h2r: dict, cfg: Config) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(12.5, 4.6), gridspec_kw={"wspace": 0.45, "width_ratios": [1.3, 1]}
    )
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]
    order = (
        means.group_by("position_group")
        .agg(pl.col("rate_dot").median())
        .sort("rate_dot", descending=True)["position_group"]
        .to_list()
    )
    rng = np.random.default_rng(0)
    for i, g in enumerate(order):
        for k, (m, colour) in enumerate((("dot", LEAGUE_C), ("habit", POSE_C))):
            v = means.filter(pl.col("position_group") == g)[f"rate_{m}"].drop_nulls().to_numpy()
            if v.size == 0:
                continue
            y = i + (k - 0.5) * 0.36
            ax.scatter(
                v,
                y + rng.uniform(-0.1, 0.1, v.size),
                s=12,
                color=colour,
                alpha=0.75,
                linewidth=0,
                label=None if i else f"{m} width",
            )
            ax.plot([np.median(v)] * 2, [y - 0.15, y + 0.15], color=INK, linewidth=1.6)
    n = [means.filter(pl.col("position_group") == g).height for g in order]
    ax.set_yticks(
        range(len(order)),
        [f"{g} ({k})" for g, k in zip(order, n, strict=True)],
        fontsize=8,
        color=INK_2,
    )
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlabel(
        "lanes closed per possession faced (player mean, 20 matches)", fontsize=8, color=INK_2
    )
    ax.set_title(
        "Who closes passing lanes?  dot = player, bar = median", loc="left", fontsize=9, color=INK
    )
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK_2)
    style(ax)

    ax = axes[1]
    bands = list(h2r["by_band"])
    items = [("all", h2r["measured_vs_dot"])] + [(b, h2r["by_band"][b]) for b in bands]
    for i, (_lab, r) in enumerate(items):
        ax.plot([r["lo"], r["hi"]], [i, i], color=POSE_C, linewidth=2, solid_capstyle="round")
        ax.scatter([r["R"]], [i], s=46, color=POSE_C, edgecolor=SURFACE, linewidth=1.2, zorder=3)
    ax.axvline(1.0, color=MUTED, linewidth=0.8)
    ax.set_yticks(
        range(len(items)),
        [f"{lab}\nR = {r['R']:.2f}, {r['den']} dot lanes" for lab, r in items],
        fontsize=7.5,
        color=INK_2,
    )
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlabel("lanes closed: measured body / 0.30 m dot  (95% CI)", fontsize=8, color=INK_2)
    ax.set_title(
        "How much does the dot undercount?\n2 pose matches, by distance from the ball",
        loc="left",
        fontsize=9,
        color=INK,
    )
    style(ax)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIG_DIR / "phase7b_shadow.png",
        dpi=int(cfg.figures.dpi),
        bbox_inches="tight",
        facecolor=SURFACE,
    )
    plt.close(fig)


def choice_figure(r3: dict, ar: dict, cfg: Config) -> None:
    items = []
    lg = r3["league"]
    if "boot" in lg:
        items.append(
            (
                "league, dot (H3, match bootstrap)",
                lg["fit"]["beta_shadowed"],
                lg["boot"]["lo_shadowed"],
                lg["boot"]["hi_shadowed"],
                LEAGUE_C,
            )
        )

    def wald(label, res, colour):
        f = (res or {}).get("fit") if isinstance(res, dict) and "fit" in res else res
        if f and np.isfinite(f.get("beta_shadowed", np.nan)):
            b, se = f["beta_shadowed"], f["se_shadowed"]
            items.append((label, b, b - 1.96 * se, b + 1.96 * se, colour))

    wald("pose, measured body (Wald)", r3["pose_measured"], POSE_C)
    wald("pose, dot, same sets (Wald)", r3["pose_dot_same_sets"], POSE_C)
    wald("arm: dot 0.50 m", ar["dot50"]["choice"], MUTED)
    wald("arm: detected receivers only", ar["receiver_detected"]["choice"], MUTED)
    for name in ARM_STAGES:
        a = ar.get(name, {})
        if not a.get("not_run") and np.isfinite(a.get("beta", np.nan)):
            items.append(
                (
                    f"arm: {name.replace('_', ' ')}",
                    a["beta"],
                    a["beta"] - 1.96 * a["se"],
                    a["beta"] + 1.96 * a["se"],
                    MUTED,
                )
            )
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(items) + 1.4))
    fig.patch.set_facecolor(SURFACE)
    for i, (_, b, lo, hi, c) in enumerate(items):
        ax.plot([lo, hi], [i, i], color=c, linewidth=2, solid_capstyle="round")
        ax.scatter([b], [i], s=46, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=3)
    ax.axvline(0.0, color=MUTED, linewidth=0.8)
    ax.set_yticks(range(len(items)), [it[0] for it in items], fontsize=8, color=INK_2)
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlabel(
        "conditional-logit coefficient of 'lane closed'  (< 0: passers avoid it)",
        fontsize=8,
        color=INK_2,
    )
    ax.set_title("Do passers avoid shadowed teammates?", loc="left", fontsize=9, color=INK)
    style(ax)
    fig.savefig(
        FIG_DIR / "phase7b_choice.png",
        dpi=int(cfg.figures.dpi),
        bbox_inches="tight",
        facecolor=SURFACE,
    )
    plt.close(fig)


# --------------------------------------------------------------------------- report


def fmt(x, d: int = 2) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def ci(r: dict, key: str = "r_full") -> str:
    return f"{fmt(r[key])} [{fmt(r[key + '_lo'])}, {fmt(r[key + '_hi'])}]"


def write_report(ctx: dict, cfg: Config) -> None:
    r1, r2, r3, r4 = ctx["h1"], ctx["h2"], ctx["h3"], ctx["h4"]
    lg = r3["league"]
    m = r2["measured_vs_dot"]
    verdict = ctx["verdict"]
    lines = [
        "# Phase 7b - the defender shadow: passing lanes a defender closes\n\n",
        "Generated by `scripts/shadow_eval.py`; pre-registered in "
        "[phase7b_analysis_plan.md](phase7b_analysis_plan.md) before any real-data run of the "
        "Phase 7b code (deviations: its section 9).\n\n",
        "## Verdict (decision ladder, plan §6)\n\n",
        f"**{verdict['sentence']}** — H1 {'pass' if r1['passes'] else 'fail'}, "
        f"H2 {'pass' if r2['passes'] else 'fail'}, H3 {'pass' if r3['passes'] else 'fail'}. "
        f"H1 needs both lower bounds above 0: `rate_dot` {fmt(r1['dot']['r_full_lo'])}, "
        f"position removed {fmt(r1['dot_posrem']['r_full_lo'])}. The ladder stops at the first "
        "failed test; later tests are reported as measured but decide nothing.\n\n",
        f"- **H1 trait.** Across-match r_full of `rate_dot` = {ci(r1['dot'])} over "
        f"{r1['dot']['n']} players (median {fmt(r1['dot']['units_per_player_median'], 0)} "
        f"qualifying matches each); position removed {ci(r1['dot_posrem'])} "
        f"({r1['dot_posrem']['n']} players).\n",
        f"- **H2 undercount.** On the 2 pose matches the measured body closes R = {fmt(m['R'])} "
        f"[{fmt(m['lo'])}, {fmt(m['hi'])}] times the lanes the 0.30 m dot closes "
        f"({m['num']} vs {m['den']} lane-defender closures, {m['rows']} usable rows, "
        f"{m['possessions']} possessions); X = {r2['X_pct']} %. Median measured lane width "
        f"{fmt(r2['median_width_measured_m'])} m (ground band), canonical "
        f"{fmt(r2['median_width_canonical_m'])} m.\n",
    ]
    if "boot" in lg:
        lines.append(
            f"- **H3 pass choice.** β(closed by the dot) = {fmt(lg['fit']['beta_shadowed'], 3)} "
            f"[{fmt(lg['boot']['lo_shadowed'], 3)}, {fmt(lg['boot']['hi_shadowed'], 3)}] "
            f"(match-cluster bootstrap, {int(lg['boot']['reps'])} reps, "
            f"{int(lg['boot']['failures'])} failed fits), {int(lg['fit']['n_sets'])} choice sets, "
            f"{int(lg['fit']['n_rows'])} lanes.\n"
        )
    lines += [
        f"- **H4 ranking (descriptive).** Spearman per qualifying player-match: measured vs dot "
        f"{fmt(r4['measured_vs_dot']['rho'])} (n = {r4['measured_vs_dot']['n']}), measured vs "
        f"canonical {fmt(r4['measured_vs_canonical']['rho'])}, habit vs dot "
        f"{fmt(r4['habit_vs_dot']['rho'])} (n = {r4['habit_vs_dot']['n']}).\n",
        f"\n{verdict['licensed']}\n",
        "\n## 0. Data\n\n",
        md(ctx["funnel"], 0),
        f"\nLane origin fell back to the carrier at {ctx['origin_carrier_share']:.1%} of instants "
        "(ball not detected). Qualifying player-match: "
        f">= {cfg.shadow.min_possessions_per_match} possessions faced while detected; "
        f"{ctx['n_qualifying']} of {ctx['n_player_matches']} player-matches qualify.\n",
        "\n## 1. H1 - is the shadow rate a trait?\n\n",
        "Matches in chronological order, odd vs even, each half possession-weighted; players with "
        f">= {cfg.validation.min_matches_per_player} qualifying matches; bootstrap over players "
        f"({cfg.validation.bootstrap_reps} reps), {cfg.validation.random_halvings} random "
        "halvings.\n\n",
        md(
            pl.DataFrame(
                [
                    {
                        "metric": k,
                        "players": r["n"],
                        "r_half": r["r_half"],
                        "rho_half": r["rho_half"],
                        "r_full": r["r_full"],
                        "lo": r["r_full_lo"],
                        "hi": r["r_full_hi"],
                        "random halvings": r["random_mean"],
                        "x data for 0.8": r["lengthening_for_0_8"],
                    }
                    for k, r in ((k, r1[k]) for k in ("dot", "dot_posrem", "habit", "habit_posrem"))
                ]
            ),
            2,
        ),
        f"\nHabit calibration c (lane width / projected width): {ctx['c_text']}.\n",
        "\n## 2. H2 - how much does the dot undercount? (pose matches)\n\n",
        md(
            pl.DataFrame(
                [
                    {"ratio": k, **{kk: v[kk] for kk in ("R", "lo", "hi", "num", "den", "rows")}}
                    for k, v in r2.items()
                    if isinstance(v, dict) and "R" in v
                ]
            ),
            3,
        ),
        "\nBy distance from the ball (measured / dot):\n\n",
        md(
            pl.DataFrame(
                [
                    {"band": k, **{kk: v[kk] for kk in ("R", "lo", "hi", "num", "den")}}
                    for k, v in r2["by_band"].items()
                ]
            ),
            3,
        ),
        "\nUsable share of detected lane-defender rows (the measured body exists):\n\n",
        md(pl.DataFrame(r2["usable_by_band"]), 3),
        "\nInclusion bias (usable vs not):\n\n",
        md(pl.DataFrame(r2["inclusion"]), 3),
        "\n![shadow](figures/phase7b_shadow.png)\n",
        "\n## 3. H3 - do passers avoid shadowed teammates?\n\n",
        f"Choice sets: {json.dumps(lg['counts'])}. Covariates fixed in advance: "
        f"{', '.join(cfg.shadow.choice_covariates)}.\n\n",
    ]
    if "fit" in lg:
        names = ["shadowed", *cfg.shadow.choice_covariates]
        lines.append(
            md(
                pl.DataFrame(
                    [
                        {
                            "term": n,
                            "beta": lg["fit"][f"beta_{n}"],
                            "se": lg["fit"][f"se_{n}"],
                            "boot lo": lg.get("boot", {}).get(f"lo_{n}", np.nan),
                            "boot hi": lg.get("boot", {}).get(f"hi_{n}", np.nan),
                        }
                        for n in names
                    ]
                ),
                3,
            )
        )
        lines += ["\nRaw rates (share of lanes chosen):\n\n", md(pl.DataFrame(lg["raw"]), 3)]
    lines.append(
        "\nPose matches (descriptive; only sets where every credited lane defender has a "
        f"measured body; {r3['disagreeing_lanes']} lanes differ between dot and body):\n\n"
    )
    rows = []
    for k in ("pose_measured", "pose_dot_same_sets", "pose_both"):
        f = r3[k].get("fit")
        if f:
            rows.append(
                {
                    "model": k,
                    "beta shadowed": f["beta_shadowed"],
                    "se": f["se_shadowed"],
                    "beta measured (both)": f.get("beta_cm_f", np.nan),
                    "sets": f["n_sets"],
                }
            )
    if rows:
        lines.append(md(pl.DataFrame(rows), 3))
    lines += ["\n![choice](figures/phase7b_choice.png)\n", "\n## 4. Secondary arms\n\n"]
    arm_rows = []
    ar = ctx["arms"]
    for name in ("dot50", "undetected_defenders", "receiver_detected", *ARM_STAGES):
        a = ar.get(name, {})
        if a.get("not_run"):
            arm_rows.append(
                {
                    "arm": name,
                    "r_full": np.nan,
                    "lo": np.nan,
                    "hi": np.nan,
                    "beta": np.nan,
                    "note": "not run",
                }
            )
            continue
        rel = a.get("rel", {})
        beta = a.get("beta", (a.get("choice") or {}).get("beta_shadowed", np.nan))
        arm_rows.append(
            {
                "arm": name,
                "r_full": rel.get("r_full", np.nan),
                "lo": rel.get("r_full_lo", np.nan),
                "hi": rel.get("r_full_hi", np.nan),
                "beta": beta,
                "note": "",
            }
        )
    tw = ar["threat_weighted"]
    arm_rows.append(
        {
            "arm": "threat_weighted",
            "r_full": tw["rel"]["r_full"],
            "lo": tw["rel"]["r_full_lo"],
            "hi": tw["rel"]["r_full_hi"],
            "beta": np.nan,
            "note": f"rho vs dot {tw['rho_vs_dot']:.2f}; lanes with a look-up "
            f"{tw['lanes_with_xt']:.0%}",
        }
    )
    lines.append(md(pl.DataFrame(arm_rows), 2))
    lines.append(
        f"\nFull-height body vs dot (H2 arm): R = {fmt(r2['full_vs_dot']['R'])} "
        f"[{fmt(r2['full_vs_dot']['lo'])}, {fmt(r2['full_vs_dot']['hi'])}].\n"
    )
    lines += [
        "\n## 5. ICC (player within team, per player-match)\n\n",
        md(
            pl.DataFrame(
                [
                    {
                        "metric": k,
                        "method": v["method"],
                        "rows": v["n_rows"],
                        "players": v["n_players"],
                        "ICC player": v["icc_player"],
                        "lo": v.get("icc_player_lo", np.nan),
                        "hi": v.get("icc_player_hi", np.nan),
                        "ICC team": v["icc_team"],
                        "boot failures": v.get("boot_failures", 0),
                    }
                    for k, v in ctx["icc"].items()
                ]
            ),
            2,
        ),
        "\n## 6. Position groups\n\n",
        "Expected in advance (already seen in the prototype): forwards and midfielders above "
        "full-backs and centre-backs.\n\n",
        md(
            pl.DataFrame(
                [{"metric": k, **v} for k, v in ctx["positions"].items() if k != "by_group"]
            ),
            3,
        ),
        "\n",
        md(pl.DataFrame(ctx["positions"]["by_group"]), 3),
        "\n## 7. Team level (descriptive, 40 team-matches)\n\n",
        md(pl.DataFrame([{"pair": k, **v} for k, v in ctx["team"].items()]), 2),
        "\nNo causal reading: pressing teams both shadow more and face shorter possessions.\n",
    ]
    REPORT.write_text("".join(lines), encoding="utf-8", newline="\n")


def verdict_of(r1: dict, r2: dict, r3: dict, r4: dict) -> dict:
    a = r1["passes"]
    b = r2["passes"] if a else None
    c = r3["passes"] if a and b else None
    key = (a, b, c) if a and b else ((a, False, None) if a else (False, None, None))
    sentence = LADDER[key]
    x = r2["X_pct"]
    licensed = {
        "positive": "Headline clause licensed (plan §6): *... and from ordinary tracking we "
        "measure "
        "the passing lanes a defender closes — a habit that stays stable for the same defender "
        f"across matches and that a point-player model undercounts by about {x} %.*",
        LADDER[(True, True, False)]: "Licensed sentence (to the user; headline unchanged): *a "
        f"stable trait that a point-player model undercounts by about {x} %, not shown to deter "
        "passes.*",
        LADDER[(True, False, None)]: "Licensed sentence (to the user; headline unchanged): *a "
        "stable trait measurable from tracking; the body does not change it measurably.*",
        LADDER[(False, None, None)]: "Headline unchanged; reported as a null.",
    }[sentence]
    if r4["measured_vs_dot"]["rho"] >= 0.9:
        licensed += (
            " H4: ρ(measured, dot) >= 0.9, so no wording may imply that the body "
            "reorders defenders."
        )
    return {"key": list(key), "sentence": sentence, "licensed": licensed}


# --------------------------------------------------------------------------- main


def funnel_table(cfg: Config) -> pl.DataFrame:
    rows = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(funnel_dir(cfg, "cover_lanes").glob("*.json"))
    ]
    df = pl.DataFrame(rows)
    keep = [
        c
        for c in (
            "possessions",
            "not_restart",
            "not_fully_extrapolated",
            "instants",
            "carrier_in_tracking",
            "carrier_detected",
            "lanes",
            "lane_defender_rows",
            "measured_rows",
        )
        if c in df.columns
    ]
    return df.select(pl.col(keep).sum()).transpose(
        include_header=True, header_name="step", column_names=["count"]
    )


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    log_dir = cfg.paths.outputs_root / "logs"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load(cfg)
    if data is None:
        raise typer.BadParameter("run scripts.build_cover_shadow first")
    lanes, shadow, exposure = data
    order = match_order(cfg)
    pos = positions_table(cfg)
    hab = habits(cfg)
    pose_ids = [int(m) for m in cfg.data.pose_match_ids]
    cal = cover.habit_calibration(
        shadow.filter(pl.col("match_id").is_in(pose_ids) & pl.col("defender_detected"))
    )
    shadow = with_habit(shadow, hab, cal["pooled"])
    log_stage(
        log_dir,
        "shadow_eval",
        "start",
        lanes=lanes.height,
        shadow_rows=shadow.height,
        c=round(cal["pooled"], 3),
    )

    ppm = cover.per_player_match(shadow, exposure, widths(cfg), cfg)
    # the dot on exactly the rows the measured body could judge (H4, same-row comparison)
    same = cover.per_player_match(
        shadow.filter(pl.col("width_measured_m").is_not_null()),
        exposure,
        {"dot_judged": float(cfg.shadow.dot_width_m)},
        cfg,
    ).select("match_id", "player_id", "rate_dot_judged")
    ppm = ppm.join(same, on=["match_id", "player_id"], how="left")
    flagged = lane_flags(lanes, shadow, cfg)

    r1 = h1(cfg, ppm, pos, order)
    log_stage(
        log_dir,
        "shadow_eval",
        "h1",
        r_full=round(r1["dot"]["r_full"], 3),
        posrem=round(r1["dot_posrem"]["r_full"], 3),
    )
    r2 = h2(cfg, lanes, shadow, exposure)
    log_stage(log_dir, "shadow_eval", "h2", R=round(r2["measured_vs_dot"]["R"], 3))
    r3 = h3(cfg, flagged)
    log_stage(
        log_dir,
        "shadow_eval",
        "h3",
        beta=round(r3["league"].get("fit", {}).get("beta_shadowed", float("nan")), 3),
    )
    r4 = h4(ppm, cfg)
    ar = arms(cfg, lanes, shadow, exposure, flagged, order)
    means = player_means(ppm, pos)
    origin_share = float(
        lanes.group_by("match_id", "instant_id")
        .agg(pl.col("origin_is_carrier").first())["origin_is_carrier"]
        .mean()
    )
    t_res, tdf = team_level(cfg, ppm, lanes)
    c_text = ", ".join(f"{k} {v:.3f}" for k, v in cal.items() if not k.startswith("n"))
    ctx = {
        "h1": r1,
        "h2": r2,
        "h3": r3,
        "h4": r4,
        "arms": ar,
        "icc": iccs(cfg, ppm),
        "positions": positions(means, ppm, pos),
        "team": t_res,
        "calibration": cal,
        "c_text": c_text,
        "funnel": funnel_table(cfg),
        "origin_carrier_share": origin_share,
        "n_qualifying": int(ppm["qualifies"].sum()),
        "n_player_matches": ppm.height,
        "verdict": verdict_of(r1, r2, r3, r4),
    }
    ppm.write_parquet(OUT_DIR / "per_player_match.parquet")
    means.write_parquet(OUT_DIR / "player_means.parquet")
    tdf.write_parquet(OUT_DIR / "team_level.parquet")
    (OUT_DIR / "results.json").write_text(
        json.dumps({k: v for k, v in ctx.items() if k != "funnel"}, indent=2, default=str),
        encoding="utf-8",
    )
    shadow_figure(means, r2, cfg)
    choice_figure(r3, ar, cfg)
    write_report(ctx, cfg)
    log_stage(log_dir, "shadow_eval", "success", verdict=ctx["verdict"]["sentence"])


if __name__ == "__main__":
    app()
