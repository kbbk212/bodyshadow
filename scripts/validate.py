"""Phase 7: is any defender metric a stable property of the player? Run exactly as pre-registered.

    uv run python -m scripts.validate --config configs/paths.yaml

Runs `docs/phase7_analysis_plan.md`: across-match split-half reliability and ICC of the body-habit
metrics estimated from tracking (W width, F facing) against the speed yardstick S and the
surrogate xGPpos M2; the bridge from the predicted habit in a player's *other* matches to his
measured body; within-match reliability of the pose-measured M1 and M3; position groups; face
validity; team level. Writes `docs/phase7_validation.md`,
`docs/figures/phase7_{reliability,positions,team}.png` and `outputs/phase7/`.

Needs Phases 4a, 5b, 6a and 6b outputs (`surrogate_pred` with `facing_cos_hat`).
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
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.shadow.evaluate import with_unique_possessions  # noqa: E402
from bodyshadow.surrogate.apply import fit_final, predict_match  # noqa: E402

app = typer.Typer(add_completion=False)
OUT_DIR = Path("outputs/phase7")
FIG_DIR = Path("docs/figures")
REPORT = Path("docs/phase7_validation.md")
LEAGUE = {
    "W": "width habit (m)",
    "F": "facing habit (cos)",
    "S": "speed (m/s)",
    "M2": "surrogate xGPpos/90",
}
POSE = {"M1": "measured xGPpos (within match)", "M3": "lane-width trait (within match)"}
LADDER = {
    (True, True, True): "a stable, body-linked defender trait that ordinary tracking can measure",
    (True, True, False): "a stable trait that tracks the measured body, but not separable from "
    "how the defender moves",
    (True, False, None): "a stable movement-derived trait, not shown to reflect the body",
    (False, None, None): "not shown to be a stable trait at this sample",
}
# palette: the validated reference pair
# (blue = league metrics from tracking, orange = pose-measured)
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
LEAGUE_C, POSE_C = "#2a78d6", "#eb6834"


# --------------------------------------------------------------------------- data


def match_order(cfg: Config) -> dict[int, int]:
    """Chronological rank of every match, from `matches.json` kick-off times."""
    rows = json.loads((cfg.paths.raw_root / "matches.json").read_text(encoding="utf-8"))
    dated = sorted((r["date_time"], int(r["id"])) for r in rows)
    return {mid: i for i, (_, mid) in enumerate(dated)}


def habits(cfg: Config, pred: pl.LazyFrame | None = None) -> pl.DataFrame:
    """Per `(match, player)` over covered defender-frames: W, F, S and covered seconds."""
    root = cfg.paths.derived_root
    pred = scan(root, "surrogate_pred") if pred is None else pred
    feats = scan(root, "surrogate_features").select(
        "match_id", "frame", "player_id", "team_id", "speed"
    )
    hz = float(cfg.stream.subsample_hz)
    return (
        pred.filter(pl.col("usable"))
        .join(feats, on=["match_id", "frame", "player_id"])
        .group_by("match_id", "player_id")
        .agg(
            pl.col("team_id").first(),
            (pl.len() / hz).alias("covered_s"),
            pl.col("width_hat").mean().alias("W"),
            pl.col("facing_cos_hat").mean().alias("F"),
            pl.col("speed").mean().alias("S"),
        )
        .collect(engine="streaming")
    )


def units(df: pl.DataFrame, metric: str, weight: str, order: dict[int, int], min_s: float):
    return df.filter(pl.col(weight) >= min_s).select(
        "player_id",
        pl.col("match_id").replace_strict(order, return_dtype=pl.Int64).alias("order"),
        pl.col(metric).cast(pl.Float64).alias("value"),
        pl.col(weight).cast(pl.Float64).alias("weight"),
    )


def m2_table(cfg: Config) -> pl.DataFrame:
    return pl.read_parquet("outputs/phase6/league_xgppos_per90.parquet").select(
        "match_id",
        "player_id",
        "team_id",
        pl.col("xgppos_per90").alias("M2"),
        "usable_defensive_s",
        "sum_dV_s",
    )


# --------------------------------------------------------------------------- analyses


def across_match(cfg: Config, hab: pl.DataFrame, m2: pl.DataFrame, order: dict) -> dict:
    v = cfg.validation
    min_s = float(v.min_exposure_per_match_s)
    out = {}
    for metric in ("W", "F", "S"):
        out[metric] = R.reliability(
            units(hab, metric, "covered_s", order, min_s),
            float(v.min_minutes_per_half) * 60,
            int(v.bootstrap_reps),
            int(v.random_halvings),
            0,
            int(v.min_matches_per_player),
        )
    out["M2"] = R.reliability(
        units(m2, "M2", "usable_defensive_s", order, min_s),
        float(v.min_minutes_per_half) * 60,
        int(v.bootstrap_reps),
        int(v.random_halvings),
        0,
        int(v.min_matches_per_player),
    )
    return out


def iccs(cfg: Config, hab: pl.DataFrame, m2: pl.DataFrame) -> dict:
    v = cfg.validation
    min_s = float(v.min_exposure_per_match_s)
    out = {}
    tables = {
        m: hab.filter(pl.col("covered_s") >= min_s).select(
            "player_id", "team_id", pl.col(m).alias("value")
        )
        for m in ("W", "F", "S")
    }
    tables["M2"] = m2.filter(pl.col("usable_defensive_s") >= min_s).select(
        "player_id", "team_id", pl.col("M2").alias("value")
    )
    for m, t in tables.items():
        t = t.drop_nulls()
        res = icc.icc_mixed(t)
        if res["method"] == "mixedlm":
            res |= icc.bootstrap_icc(t, int(v.icc_bootstrap_reps), 0)
        out[m] = res
    return out


def bridge(cfg: Config, order: dict) -> tuple[dict, pl.DataFrame]:
    """Measured habit in the pose match vs the habit predicted in the player's *other* matches by
    the LOMO model that never saw his pose match; partial r given his speed there."""
    root = cfg.paths.derived_root
    v = cfg.validation
    min_s = float(v.min_exposure_per_match_s)
    pose = [int(m) for m in cfg.data.pose_match_ids]
    table = with_unique_possessions(scan(root, "surrogate_train").collect(), cfg)
    measured = table.group_by("match_id", "player_id").agg(
        pl.col("projected_width_m").mean().alias("W_meas"),
        pl.col("facing_rel_cos").mean().alias("F_meas"),
        pl.len().alias("n_meas"),
    )
    teams = scan(root, "surrogate_features", pose).select("player_id", "team_id").unique().collect()
    team_matches = scan(root, "surrogate_features").select("match_id", "team_id").unique().collect()
    rows = []
    for held in pose:
        fm = fit_final(table.filter(pl.col("match_id") != held), cfg)  # never saw `held`
        players = measured.filter(pl.col("match_id") == held)["player_id"].to_list()
        their_teams = teams.filter(pl.col("player_id").is_in(players))["team_id"].unique()
        others = team_matches.filter(
            pl.col("team_id").is_in(their_teams) & ~pl.col("match_id").is_in(pose)
        )["match_id"].unique()
        preds = []
        for mid in sorted(others.to_list()):
            feats = (
                scan(root, "surrogate_features", [mid])
                .filter(pl.col("player_id").is_in(players))
                .collect()
            )
            if feats.height:
                preds.append(predict_match(feats, fm))
        if not preds:
            continue
        hab = habits(cfg, pl.concat(preds).lazy()).filter(pl.col("covered_s") >= min_s)
        per_player = hab.group_by("player_id").agg(
            *[
                ((pl.col(m) * pl.col("covered_s")).sum() / pl.col("covered_s").sum()).alias(m)
                for m in ("W", "F", "S")
            ],
            pl.len().alias("other_matches"),
            pl.col("covered_s").sum(),
        )
        rows.append(per_player.join(measured.filter(pl.col("match_id") == held), on="player_id"))
    df = pl.concat(rows).drop_nulls(["W", "W_meas"])
    reps = int(v.bootstrap_reps)
    res = {}
    for m in ("W", "F"):
        d = df.drop_nulls([m, f"{m}_meas", "S"])
        x, y, z = d[m].to_numpy(), d[f"{m}_meas"].to_numpy(), d["S"].to_numpy()
        res[m] = {
            "plain": R.bootstrap_corr(x, y, reps, 0),
            "given_speed": R.bootstrap_corr(x, y, reps, 0, z=z),
            "speed_vs_measured": R.bootstrap_corr(z, y, reps, 0),
        }
    res["n_players"] = df.height
    res["other_matches_median"] = float(df["other_matches"].median())
    return res, df


def same_match_reference(cfg: Config) -> dict:
    """Per-player means of the LOMO out-of-fold width prediction vs measured, in the pose match:
    how well a player's *average* is recovered when the match itself is held out."""
    oof = pl.read_parquet("outputs/phase6/oof.parquet").filter(pl.col("target") == "width")
    pp = oof.group_by("match_id", "player_id").agg(
        pl.col("y").mean(), pl.col("surrogate").mean(), pl.len().alias("n")
    )
    return R.bootstrap_corr(
        pp["surrogate"].to_numpy(), pp["y"].to_numpy(), int(cfg.validation.bootstrap_reps), 0
    ) | {"n_players": pp.height}


def within_match(cfg: Config) -> dict:
    v = cfg.validation
    poss = pl.read_parquet("outputs/phase5/xgppos_per_possession.parquet")
    m1 = poss.filter(pl.col("usable_defensive_s") > 0).select(
        (pl.col("match_id").cast(pl.Int64) * 1_000_000 + pl.col("player_id")).alias("player_id"),
        pl.col("possession_id").cast(pl.Int64).alias("order"),
        (pl.col("sum_dV_s") / pl.col("usable_defensive_s")).alias("value"),
        pl.col("usable_defensive_s").cast(pl.Float64).alias("weight"),
    )
    root = cfg.paths.derived_root
    fixed = float(cfg.passblock.fixed_shadow_width_m)
    passes = scan(root, "passes").select("match_id", "pass_id", "frame_event")
    m3 = (
        scan(root, "pass_defender_features")
        .filter(pl.col("slot").is_not_null() & pl.col("body_usable") & ~pl.col("padded"))
        .join(passes, on=["match_id", "pass_id"])
        .select(
            (pl.col("match_id").cast(pl.Int64) * 1_000_000 + pl.col("player_id")).alias(
                "player_id"
            ),
            pl.col("frame_event").cast(pl.Int64).alias("order"),
            (pl.col("width_union_m") - fixed).cast(pl.Float64).alias("value"),
            pl.lit(1.0).alias("weight"),
        )
        .collect()
    )
    return {
        "M1": R.reliability(
            m1, float(v.min_exposure_per_half_s), int(v.bootstrap_reps), int(v.random_halvings), 0
        ),
        "M3": R.reliability(
            m3, float(v.min_passes_per_half), int(v.bootstrap_reps), int(v.random_halvings), 0
        ),
    }


def player_means(hab: pl.DataFrame, min_s: float) -> pl.DataFrame:
    q = hab.filter(pl.col("covered_s") >= min_s)
    return q.group_by("player_id").agg(
        *[
            ((pl.col(m) * pl.col("covered_s")).sum() / pl.col("covered_s").sum()).alias(m)
            for m in ("W", "F", "S")
        ],
        pl.len().alias("matches"),
        (pl.col("covered_s").sum() / 60).alias("covered_min"),
        pl.col("team_id").mode().first(),
    )


def positions(cfg: Config, means: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    groups = (
        scan(cfg.paths.parquet_root, "players")
        .select("player_id", pl.col("position_group").cast(pl.String))
        .unique("player_id")
        .collect()
    )
    d = means.join(groups, on="player_id", how="left").drop_nulls("position_group")
    m1 = pl.read_parquet("outputs/phase5/xgppos_per90.parquet").select(
        "player_id", pl.col("position_group").cast(pl.String), pl.col("xgppos_per90").alias("M1")
    )
    out = {}
    for metric, data in (("W", d), ("F", d), ("S", d), ("M1", m1)):
        samples = [g[metric].drop_nulls().to_numpy() for _, g in data.group_by("position_group")]
        samples = [s for s in samples if s.size >= 2]
        n, k = sum(s.size for s in samples), len(samples)
        h, p = kruskal(*samples) if k >= 2 else (np.nan, np.nan)
        out[metric] = {
            "H": float(h),
            "p": float(p),
            "n": n,
            "groups": k,
            "eps2": float((h - k + 1) / (n - k)) if n > k else float("nan"),
        }
    return out, d


def face_validity(cfg: Config, hab: pl.DataFrame, pos: pl.DataFrame) -> pl.DataFrame:
    v = cfg.validation
    min_s = float(v.min_exposure_per_match_s)
    q = hab.filter(pl.col("covered_s") >= min_s)
    multi = pos.filter(pl.col("matches") >= int(v.min_matches_per_player))
    top = multi.sort(["W", "player_id"], descending=[True, False]).head(int(v.top_n))
    rng = np.random.default_rng(0)
    los, his = [], []
    for pid in top["player_id"].to_list():
        g = q.filter(pl.col("player_id") == pid)
        w, c = g["W"].to_numpy(), g["covered_s"].to_numpy()
        boots = []
        for _ in range(int(v.bootstrap_reps)):
            i = rng.integers(0, w.size, w.size)
            boots.append(float((w[i] * c[i]).sum() / c[i].sum()))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        los.append(lo)
        his.append(hi)
    speed_rank = multi.with_columns(pl.col("S").rank(descending=True).alias("speed_rank"))
    return (
        top.with_columns(pl.Series("W_lo", los), pl.Series("W_hi", his))
        .join(speed_rank.select("player_id", "speed_rank"), on="player_id")
        .sort(["W", "player_id"], descending=[True, False])  # a join does not keep row order
        .select(
            "player_id",
            "team_id",
            "position_group",
            "matches",
            "covered_min",
            "W",
            "W_lo",
            "W_hi",
            "F",
            "S",
            "speed_rank",
        )
    )


def conceded(cfg: Config) -> pl.DataFrame:
    """Per team-match: defensive seconds and shots / goals conceded (counts and per 90)."""
    root, pq = cfg.paths.derived_root, cfg.paths.parquet_root
    hz = float(cfg.stream.subsample_hz)
    labels = scan(root, "frame_labels").filter(pl.col("defending_team_id").is_not_null())
    def_s = (
        labels.group_by("match_id", pl.col("defending_team_id").alias("team_id"))
        .agg((pl.len() / hz).alias("def_s"))
        .collect()
    )
    meta = scan(pq, "match_meta").select("match_id", "home_team_id", "away_team_id").collect()
    shots = (
        scan(pq, "events")
        .filter(pl.col("end_type").cast(pl.String) == "shot")
        .select("match_id", pl.col("team_id").alias("att"), "phase_index", "lead_to_goal")
        .collect()
        .join(meta, on="match_id")
        .with_columns(
            pl.when(pl.col("att") == pl.col("home_team_id"))
            .then(pl.col("away_team_id"))
            .otherwise(pl.col("home_team_id"))
            .alias("team_id")
        )
    )
    counts = shots.group_by("match_id", "team_id").agg(
        pl.len().alias("shots"),
        pl.col("phase_index").filter(pl.col("lead_to_goal")).n_unique().alias("goals"),
    )
    return (
        def_s.join(counts, on=["match_id", "team_id"], how="left")
        .with_columns(pl.col("shots", "goals").fill_null(0))
        .with_columns(
            (pl.col("shots") / pl.col("def_s") * 5400).alias("shots_per90"),
            (pl.col("goals") / pl.col("def_s") * 5400).alias("goals_per90"),
        )
    )


def team_level_table(cfg: Config, hab: pl.DataFrame, m2: pl.DataFrame) -> pl.DataFrame:
    """Per team-match: defensive seconds, team M2 and W, shots and goals conceded (per 90)."""
    team_m2 = m2.group_by("match_id", "team_id").agg(pl.col("sum_dV_s").sum().alias("dV_s"))
    team_w = hab.group_by("match_id", "team_id").agg(
        ((pl.col("W") * pl.col("covered_s")).sum() / pl.col("covered_s").sum()).alias("W")
    )
    t = (
        conceded(cfg)
        .join(team_m2, on=["match_id", "team_id"], how="left")
        .join(team_w, on=["match_id", "team_id"], how="left")
        .with_columns((pl.col("dV_s") / pl.col("def_s") * 5400).alias("M2_team_per90"))
    )
    return t


def team_level(cfg: Config, hab: pl.DataFrame, m2: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    t = team_level_table(cfg, hab, m2)
    reps = int(cfg.validation.bootstrap_reps)
    rng = np.random.default_rng(0)
    teams = np.array(sorted(t["team_id"].unique().to_list()))
    out = {}
    for x in ("M2_team_per90", "W"):
        for y in ("shots_per90", "goals_per90"):
            d = t.drop_nulls([x, y])
            rho = float(spearmanr(d[x], d[y]).statistic)
            boots = []
            for _ in range(reps):
                pick = rng.choice(teams, teams.size, replace=True)
                b = pl.concat([d.filter(pl.col("team_id") == tm) for tm in pick])
                if b.height > 3:
                    boots.append(spearmanr(b[x], b[y]).statistic)
            lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            out[f"{x} vs {y}"] = {"rho": rho, "lo": float(lo), "hi": float(hi), "n": d.height}
    return out, t


def position_adjusted(cfg: Config, hab: pl.DataFrame, bdf: pl.DataFrame, order: dict) -> dict:
    """Post-hoc (analysis plan deviation D1): is the habit the player's, or his position's?

    Across matches: the same split-half on each match value minus its position group's
    exposure-weighted mean. Bridge: partial r given speed *and* position-group dummies.
    """
    v = cfg.validation
    min_s = float(v.min_exposure_per_match_s)
    groups = (
        scan(cfg.paths.parquet_root, "players")
        .select("player_id", pl.col("position_group").cast(pl.String))
        .unique("player_id")
        .collect()
    )
    q = hab.filter(pl.col("covered_s") >= min_s).join(groups, on="player_id", how="inner")
    out = {}
    for m in ("W", "F"):
        centre = (pl.col(m) * pl.col("covered_s")).sum().over("position_group") / pl.col(
            "covered_s"
        ).sum().over("position_group")
        resid = q.with_columns((pl.col(m) - centre).alias(f"{m}_resid"))
        out[f"{m}_across"] = R.reliability(
            units(resid, f"{m}_resid", "covered_s", order, min_s),
            float(v.min_minutes_per_half) * 60, int(v.bootstrap_reps), int(v.random_halvings), 0,
            int(v.min_matches_per_player),
        )  # fmt: skip
        d = bdf.join(groups, on="player_id", how="inner").drop_nulls([m, f"{m}_meas", "S"])
        dummies = d.select(pl.col("position_group")).to_dummies(drop_first=True).to_numpy()
        z = np.column_stack([d["S"].to_numpy(), dummies]).astype(np.float64)
        out[f"{m}_bridge"] = R.bootstrap_corr(
            d[m].to_numpy(), d[f"{m}_meas"].to_numpy(), int(v.bootstrap_reps), 0, z=z
        )
        out[f"{m}_bridge"]["position_groups"] = int(d["position_group"].n_unique())
    return out


def ladder(rel: dict, br: dict, metric: str) -> tuple[str, tuple]:
    a = rel[metric]["r_full_lo"] > 0
    b = br[metric]["plain"]["lo"] > 0 if a else None
    c = br[metric]["given_speed"]["lo"] > 0 if a and b else None
    key = (a, b, c) if a and b else ((a, False, None) if a else (False, None, None))
    return LADDER[key], (a, b, c)


# --------------------------------------------------------------------------- figures


def style(ax, grid_axis: str = "x") -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.9, axis=grid_axis)
    ax.set_axisbelow(True)


def reliability_figure(rel: dict, within: dict, br: dict, bdf: pl.DataFrame, cfg: Config) -> None:
    fig = plt.figure(figsize=(13.5, 4.8))
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.6)
    ax = fig.add_subplot(gs[0, 0])
    items = [(k, LEAGUE[k], rel[k], LEAGUE_C) for k in LEAGUE] + [
        (k, POSE[k], within[k], POSE_C) for k in POSE
    ]
    for i, (_, _label, r, c) in enumerate(items):
        ax.plot(
            [r["r_full_lo"], r["r_full_hi"]], [i, i], color=c, linewidth=2, solid_capstyle="round"
        )
        ax.scatter([r["r_full"]], [i], s=46, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        if np.isfinite(r["random_mean"]):
            ax.scatter([r["random_mean"]], [i], s=40, marker="|", color=INK_2, zorder=4)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    labels = [f"{lab}\nr = {r['r_full']:.2f}, n = {r['n']}" for _, lab, r, _ in items]
    ax.set_yticks(range(len(items)), labels, fontsize=7.5, color=INK_2)
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlim(-0.6, 1.0)
    ax.set_xlabel(
        "split-half reliability r_full, 95% CI  (| = mean of random halvings)",
        fontsize=8,
        color=INK_2,
    )
    ax.set_title(
        "Same defender, same value?\nblue: across matches, orange: within one match",
        loc="left",
        fontsize=9,
        color=INK,
    )
    style(ax)
    for k, m in enumerate(("W", "F")):
        ax = fig.add_subplot(gs[0, k + 1])
        d = bdf.drop_nulls([m, f"{m}_meas"])
        ax.scatter(d[m], d[f"{m}_meas"], s=22, color=LEAGUE_C, edgecolor=SURFACE, linewidth=0.8)
        b = br[m]
        ax.set_title(
            f"{LEAGUE[m]}\nr = {b['plain']['r']:.2f} [{b['plain']['lo']:.2f}, "
            f"{b['plain']['hi']:.2f}], {b['plain']['n']} players",
            loc="left",
            fontsize=9,
            color=INK,
        )
        ax.set_xlabel("predicted in the player's other matches", fontsize=8, color=INK_2)
        ax.set_ylabel("measured in his pose match", fontsize=8, color=INK_2)
        style(ax, "both")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIG_DIR / "phase7_reliability.png",
        dpi=int(cfg.figures.dpi),
        bbox_inches="tight",
        facecolor=SURFACE,
    )
    plt.close(fig)


def positions_figure(posdf: pl.DataFrame, cfg: Config) -> None:
    m1 = pl.read_parquet("outputs/phase5/xgppos_per90.parquet").select(
        pl.col("position_group").cast(pl.String), pl.col("xgppos_per90").alias("M1")
    )
    groups = sorted(posdf["position_group"].unique().to_list())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw={"wspace": 0.55})
    fig.patch.set_facecolor(SURFACE)
    rng = np.random.default_rng(0)
    for ax, (metric, data, colour, title) in zip(
        axes,
        (
            ("W", posdf, LEAGUE_C, f"{LEAGUE['W']} - {posdf.height} players, 20 matches"),
            ("F", posdf, LEAGUE_C, f"{LEAGUE['F']} - same players"),
            ("M1", m1, POSE_C, f"measured xGPpos/90 - {m1.height} players, 2 pose matches"),
        ),
        strict=True,
    ):
        for i, g in enumerate(groups):
            v = data.filter(pl.col("position_group") == g)[metric].drop_nulls().to_numpy()
            if v.size == 0:
                continue
            ax.scatter(
                v, i + rng.uniform(-0.18, 0.18, v.size), s=12, color=colour, alpha=0.75, linewidth=0
            )
            ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=INK, linewidth=1.6)
        counts = [
            data.filter(pl.col("position_group") == g)[metric].drop_nulls().len() for g in groups
        ]
        ticks = [f"{g} ({n})" for g, n in zip(groups, counts, strict=True)]
        ax.set_yticks(range(len(groups)), ticks, fontsize=8, color=INK_2)
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        style(ax)
    fig.suptitle(
        "Position groups (dot = player, bar = median)", x=0.01, ha="left", fontsize=10, color=INK
    )
    fig.savefig(
        FIG_DIR / "phase7_positions.png",
        dpi=int(cfg.figures.dpi),
        bbox_inches="tight",
        facecolor=SURFACE,
    )
    plt.close(fig)


def team_figure(t: pl.DataFrame, tl: dict, cfg: Config) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"wspace": 0.3})
    fig.patch.set_facecolor(SURFACE)
    for ax, x, label in (
        (axes[0], "M2_team_per90", "team surrogate xGPpos per 90 (descriptive)"),
        (axes[1], "W", "team width habit (m)"),
    ):
        d = t.drop_nulls([x, "shots_per90"])
        ax.scatter(d[x], d["shots_per90"], s=26, color=LEAGUE_C, edgecolor=SURFACE, linewidth=0.8)
        r = tl[f"{x} vs shots_per90"]
        ax.set_title(
            f"vs shots conceded per 90: Spearman {r['rho']:.2f} [{r['lo']:.2f}, "
            f"{r['hi']:.2f}], n = {r['n']}",
            loc="left",
            fontsize=9,
            color=INK,
        )
        ax.set_xlabel(label, fontsize=8, color=INK_2)
        ax.set_ylabel("shots conceded per 90 defensive min", fontsize=8, color=INK_2)
        style(ax, "both")
    fig.savefig(
        FIG_DIR / "phase7_team.png",
        dpi=int(cfg.figures.dpi),
        bbox_inches="tight",
        facecolor=SURFACE,
    )
    plt.close(fig)


# --------------------------------------------------------------------------- report


def f3(x) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


def md(df: pl.DataFrame, digits: int = 3) -> str:
    def cell(v):
        if isinstance(v, float):
            return "–" if not np.isfinite(v) else f"{v:.{digits}f}"
        return str(v)

    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(cell(v) for v in r) + " |\n" for r in df.iter_rows())


def rel_table(rel: dict, names: dict) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "metric": f"{k} {names[k]}",
                "players": r["n"],
                "units/player": r["units_per_player_median"],
                "r_half": r["r_half"],
                "rho_half": r["rho_half"],
                "r_full": r["r_full"],
                "CI lo": r["r_full_lo"],
                "CI hi": r["r_full_hi"],
                "random halvings": r["random_mean"],
                "x data for 0.8": r["lengthening_for_0_8"],
            }
            for k, r in rel.items()
        ]
    )


def write_report(ctx: dict, cfg: Config) -> None:
    rel, within, ic, br = ctx["across"], ctx["within"], ctx["icc"], ctx["bridge"]
    pa = ctx["posadj"]
    lines = [
        "# Phase 7 - is any defender metric a stable property of the player?\n\n",
        "Generated by `scripts/validate.py`; pre-registered in "
        "[phase7_analysis_plan.md](phase7_analysis_plan.md) before any number was computed.\n\n",
        "## The answer (decision ladder, plan §4)\n\n",
    ]
    for m in ("W", "F"):
        sentence, (a, b, c) = ctx["verdicts"][m]
        lines.append(
            f"- **{LEAGUE[m]}** is *{sentence}*. Across matches r_full = {rel[m]['r_full']:.2f} "
            f"[{rel[m]['r_full_lo']:.2f}, {rel[m]['r_full_hi']:.2f}] over {rel[m]['n']} players; "
            f"bridge to the measured body r = {br[m]['plain']['r']:.2f} "
            f"[{br[m]['plain']['lo']:.2f}, "
            f"{br[m]['plain']['hi']:.2f}], given speed {br[m]['given_speed']['r']:.2f} "
            f"[{br[m]['given_speed']['lo']:.2f}, {br[m]['given_speed']['hi']:.2f}] "
            f"({br['n_players']} players).\n"
        )
    lines += [
        *[
            f"- Post-hoc, position removed (deviation D1, §6b): {LEAGUE[m]} across matches "
            f"r_full = {pa[m + '_across']['r_full']:.2f} [{pa[m + '_across']['r_full_lo']:.2f}, "
            f"{pa[m + '_across']['r_full_hi']:.2f}]; bridge given speed and position "
            f"{pa[m + '_bridge']['r']:.2f} [{pa[m + '_bridge']['lo']:.2f}, "
            f"{pa[m + '_bridge']['hi']:.2f}].\n"
            for m in ("W", "F")
        ],
        f"- Yardstick: **speed** across matches r_full = {rel['S']['r_full']:.2f} "
        f"[{rel['S']['r_full_lo']:.2f}, {rel['S']['r_full_hi']:.2f}].\n",
        f"- Surrogate xGPpos (descriptive, Phase 6 rule 5): r_full = {rel['M2']['r_full']:.2f} "
        f"[{rel['M2']['r_full_lo']:.2f}, {rel['M2']['r_full_hi']:.2f}].\n",
        f"- Pose-measured, **within one match only**: M1 measured xGPpos r_full = "
        f"{within['M1']['r_full']:.2f} [{within['M1']['r_full_lo']:.2f}, "
        f"{within['M1']['r_full_hi']:.2f}]; M3 lane-width trait {within['M3']['r_full']:.2f} "
        f"[{within['M3']['r_full_lo']:.2f}, {within['M3']['r_full_hi']:.2f}]. These say whether a "
        "number is stable inside a game, not whether it is a trait.\n",
        "\n## 1. Reliability across matches (league, tracking)\n\n",
        "Matches in chronological order, odd vs even, each half exposure-weighted; a match counts "
        f"with >= {cfg.validation.min_exposure_per_match_s / 60:g} covered minutes. `x data for "
        "0.8`: how many times more matches per player a reliability of 0.8 needs "
        "(Spearman-Brown).\n\n",
        md(rel_table(rel, LEAGUE), 2),
        "\n## 2. Reliability within one match (pose-measured)\n\n",
        "Odd vs even possessions (M1) or passes (M3). Every pose defender has exactly one pose "
        "match, "
        "so this cannot test a trait.\n\n",
        md(rel_table(within, POSE), 2),
        "\n![reliability](figures/phase7_reliability.png)\n",
        "\n## 3. Does the predicted habit track the measured body? (bridge)\n\n",
        f"{br['n_players']} pose-match players with other matches (median "
        f"{br['other_matches_median']:g}). Their habit in those matches is predicted by the model "
        "trained on the *other* pose match only, so it never saw them.\n\n",
        md(
            pl.DataFrame(
                [
                    {
                        "metric": LEAGUE[m],
                        "r": br[m]["plain"]["r"],
                        "lo": br[m]["plain"]["lo"],
                        "hi": br[m]["plain"]["hi"],
                        "partial r given speed": br[m]["given_speed"]["r"],
                        "lo ": br[m]["given_speed"]["lo"],
                        "hi ": br[m]["given_speed"]["hi"],
                        "speed vs measured": br[m]["speed_vs_measured"]["r"],
                    }
                    for m in ("W", "F")
                ]
            ),
            2,
        ),
        f"\nReference: the same model's per-player average width in the held-out pose match itself "
        f"correlates r = {ctx['same_match']['r']:.2f} [{ctx['same_match']['lo']:.2f}, "
        f"{ctx['same_match']['hi']:.2f}] with the measured average "
        f"({ctx['same_match']['n_players']}"
        " players).\n",
        "\n## 4. Variance partition (ICC, per match-player)\n\n",
        md(
            pl.DataFrame(
                [
                    {
                        "metric": f"{k} {LEAGUE[k]}",
                        "method": v["method"],
                        "rows": v["n_rows"],
                        "players": v["n_players"],
                        "teams": v["n_teams"],
                        "ICC player": v["icc_player"],
                        "lo": v.get("icc_player_lo", np.nan),
                        "hi": v.get("icc_player_hi", np.nan),
                        "ICC team": v["icc_team"],
                        "boot failures": v.get("boot_failures", 0),
                    }
                    for k, v in ic.items()
                ]
            ),
            2,
        ),
        "\n## 5. Position groups\n\n",
        md(
            pl.DataFrame(
                [
                    {
                        "metric": k,
                        "n": v["n"],
                        "groups": v["groups"],
                        "H": v["H"],
                        "p": v["p"],
                        "epsilon²": v["eps2"],
                    }
                    for k, v in ctx["positions"].items()
                ]
            ),
            3,
        ),
        "\n![positions](figures/phase7_positions.png)\n",
        f"\n## 6. Face validity: the {cfg.validation.top_n} widest body habits\n\n",
        "A description of a body habit, not a ranking of defending quality. `speed_rank` is the "
        "same player's rank by speed among the same players.\n\n",
        md(ctx["top"], 2),
        "\n## 6b. Post-hoc: the player or his position? (deviation D1)\n\n",
        "Not pre-registered. Position group explains most of both habits (epsilon² above), and a "
        "player's position is the same every week, so a habit that only encodes the role would "
        "pass the ladder without saying anything about the individual. Same tests, position "
        "removed: across matches on the value minus its position group's mean; the bridge "
        "partialling out speed *and* position group.\n\n",
        md(
            pl.DataFrame(
                [
                    {
                        "metric": LEAGUE[m],
                        "across r_full (position removed)": ctx["posadj"][f"{m}_across"]["r_full"],
                        "lo": ctx["posadj"][f"{m}_across"]["r_full_lo"],
                        "hi": ctx["posadj"][f"{m}_across"]["r_full_hi"],
                        "players": ctx["posadj"][f"{m}_across"]["n"],
                        "bridge r given speed + position": ctx["posadj"][f"{m}_bridge"]["r"],
                        "lo ": ctx["posadj"][f"{m}_bridge"]["lo"],
                        "hi ": ctx["posadj"][f"{m}_bridge"]["hi"],
                        "bridge players": ctx["posadj"][f"{m}_bridge"]["n"],
                    }
                    for m in ("W", "F")
                ]
            ),
            2,
        ),  # fmt: skip
        "\n## 7. Team level (descriptive)\n\n",
        md(pl.DataFrame([{"pair": k, **v} for k, v in ctx["team"].items()]), 2),
        "\nNo causal reading: teams that defend deep have more exposure and more shots against.\n",
        "\n![team](figures/phase7_team.png)\n",
    ]
    REPORT.write_text("".join(lines), encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- main


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    log_dir = cfg.paths.outputs_root / "logs"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    order = match_order(cfg)
    hab = habits(cfg)
    m2 = m2_table(cfg)
    log_stage(log_dir, "validate", "start", player_matches=hab.height)
    across = across_match(cfg, hab, m2, order)
    log_stage(
        log_dir, "validate", "across", **{k: round(v["r_full"], 3) for k, v in across.items()}
    )
    br, bdf = bridge(cfg, order)
    log_stage(
        log_dir,
        "validate",
        "bridge",
        W=round(br["W"]["plain"]["r"], 3),
        F=round(br["F"]["plain"]["r"], 3),
        n=br["n_players"],
    )
    within = within_match(cfg)
    ic = iccs(cfg, hab, m2)
    means = player_means(hab, float(cfg.validation.min_exposure_per_match_s))
    pos, posdf = positions(cfg, means)
    top = face_validity(cfg, hab, posdf)
    tl, tdf = team_level(cfg, hab, m2)
    ctx = {
        "across": across,
        "within": within,
        "icc": ic,
        "bridge": br,
        "positions": pos,
        "top": top,
        "team": tl,
        "same_match": same_match_reference(cfg),
        "verdicts": {m: ladder(across, br, m) for m in ("W", "F")},
        "posadj": position_adjusted(cfg, hab, bdf, order),
    }
    hab.write_parquet(OUT_DIR / "habits_per_match.parquet")
    bdf.write_parquet(OUT_DIR / "bridge.parquet")
    top.write_parquet(OUT_DIR / "top_ranked.parquet")
    tdf.write_parquet(OUT_DIR / "team_level.parquet")
    slim = {k: v for k, v in ctx.items() if k != "top"}
    for k in ("across", "within"):
        slim[k] = {
            m: {kk: vv for kk, vv in r.items() if kk != "random_all"} for m, r in ctx[k].items()
        }
    (OUT_DIR / "results.json").write_text(json.dumps(slim, indent=2, default=str), encoding="utf-8")
    reliability_figure(across, within, br, bdf, cfg)
    positions_figure(posdf, cfg)
    team_figure(tdf, tl, cfg)
    write_report(ctx, cfg)
    log_stage(
        log_dir,
        "validate",
        "success",
        **{f"verdict_{m}": ctx["verdicts"][m][0] for m in ("W", "F")},
    )


if __name__ == "__main__":
    app()
