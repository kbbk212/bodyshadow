"""Phase 7e: progress conceded over expected (PCOE) as a defender trait, as pre-registered.

    uv run python -m scripts.pcoe_eval --config configs/paths.yaml

Runs `docs/phase7e_analysis_plan.md`: per (match, player) the mean residual of Phase 7c's expected
progress model over the player's engagements; the across-match split-half (T1) raw, with position
removed, and with position and the team's match removed; the decision ladder; ICC, positions,
overlap with the body habits, team level, face validity; the arms. Writes `docs/phase7e_results.md`
and `outputs/phase7e/`.

Needs `build_engagements` and `facing_eval` (its habit cache, `outputs/phase7c/habits_per_match`).
"""

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer
from scipy.stats import kruskal, spearmanr

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.metrics import icc
from bodyshadow.metrics import reliability as R
from bodyshadow.runtime.logging import log_stage
from bodyshadow.shadow import payoff
from scripts.facing_eval import _json, primary_units
from scripts.validate import conceded, match_order, md

app = typer.Typer(add_completion=False)
REPORT = Path("docs/phase7e_results.md")
VARIANTS = ("a", "b", "c")
LABELS = {"a": "raw", "b": "position removed", "c": "position + team-match removed"}


def player_matches(rows: pl.DataFrame, resid: np.ndarray, min_units: int) -> pl.DataFrame:
    """Per qualifying (match, player): n, PCOE and the three variants (§1)."""
    r = rows.with_columns(pl.Series("e", resid))
    team = r.group_by("match_id", "team_id").agg(pl.col("e").mean().alias("team_mean"))
    pm = (
        r.group_by("match_id", "player_id")
        .agg(
            pl.len().alias("n"),
            pl.col("e").mean().alias("a"),
            pl.col("team_id").first(),
            pl.col("position_group").cast(pl.String).mode().first().alias("position_group"),
        )
        .filter(pl.col("n") >= min_units)
        .join(team, on=["match_id", "team_id"], how="left")
    )

    def centred(col: str) -> pl.Expr:
        w = pl.col("n")
        return pl.col(col) - (pl.col(col) * w).sum().over("position_group") / w.sum().over(
            "position_group"
        )

    return (
        pm.with_columns((pl.col("a") - pl.col("team_mean")).alias("_c"))
        .with_columns(centred("a").alias("b"), centred("_c").alias("c"))
        .drop("_c")
        .sort("match_id", "player_id")
    )


def trait(pm: pl.DataFrame, cfg: Config, order: dict[int, int]) -> dict:
    """T1 on each variant: Phase 7's across-match split-half."""
    p = cfg.engage.pcoe
    out = {}
    for v in VARIANTS:
        units = pm.select(
            "player_id",
            pl.col("match_id").replace_strict(order, return_dtype=pl.Int64).alias("order"),
            pl.col(v).cast(pl.Float64).alias("value"),
            pl.col("n").cast(pl.Float64).alias("weight"),
        )
        res = R.reliability(
            units, float(p.min_half_units), int(cfg.engage.bootstrap_reps), int(p.halvings),
            int(cfg.engage.seed),
        )  # fmt: skip
        res.pop("random_all", None)
        res["passes"] = bool(np.isfinite(res["r_full_lo"]) and res["r_full_lo"] > 0)
        out[v] = res
    return out


def verdict(t1: dict) -> dict:
    b, c = t1["b"]["passes"], t1["c"]["passes"]
    if b and c:
        v, line = "individual performance candidate", "propose PCOE to the user (ask first)"
    elif b:
        v, line = "team-or-player", "stable, but not separable from the team's game"
    else:
        v = "not stable"
        line = "no individual defender performance metric from engagements at this data scale"
    return {"b_passes": b, "c_passes": c, "verdict": v, "action": line}


def run_variant(rows: pl.DataFrame, cfg: Config, order: dict, outcome: str, sign: float,
                min_units: int) -> dict:  # fmt: skip
    resid = sign * payoff.residuals(rows, cfg, outcome)
    pm = player_matches(rows, resid, min_units)
    t1 = trait(pm, cfg, order)
    return {v: {k: t1[v][k] for k in ("n", "r_full", "r_full_lo", "r_full_hi", "passes")}
            for v in ("b", "c")}  # fmt: skip


# --------------------------------------------------------------------------- descriptive


def icc_block(pm: pl.DataFrame, cfg: Config) -> dict:
    df = pm.select("player_id", "team_id", pl.col("a").alias("value"))
    point = icc.icc_mixed(df)
    boot = icc.bootstrap_icc(df, int(cfg.engage.pcoe.icc_bootstrap_reps), int(cfg.engage.seed))
    return {"point": point, "bootstrap": boot}


def positions(pm: pl.DataFrame) -> dict:
    groups = [g["a"].to_numpy() for _, g in pm.group_by("position_group")]
    h, p = kruskal(*groups)
    n, k = pm.height, len(groups)
    means = {
        str(g): float(v)
        for g, v in pm.group_by("position_group")
        .agg(((pl.col("a") * pl.col("n")).sum() / pl.col("n").sum()).alias("m"))
        .iter_rows()
    }
    return {"H": float(h), "p": float(p), "eps2": float((h - k + 1) / (n - k)), "groups": k,
            "weighted_mean_by_group": means}  # fmt: skip


def habit_overlap(pm: pl.DataFrame, cfg: Config) -> dict:
    hab = pl.read_parquet(cfg.paths.outputs_root / "phase7c" / "habits_per_match.parquet")
    min_s = float(cfg.validation.min_exposure_per_match_s)
    groups = pm.group_by("player_id").agg(pl.col("position_group").mode().first())
    h = (
        hab.filter(pl.col("covered_s") >= min_s)
        .group_by("player_id")
        .agg(
            *[
                ((pl.col(c) * pl.col("covered_s")).sum() / pl.col("covered_s").sum()).alias(c)
                for c in ("F", "W", "S")
            ]
        )  # fmt: skip
        .join(groups, on="player_id", how="inner")
        .with_columns(
            [
                (pl.col(c) - pl.col(c).mean().over("position_group")).alias(c)
                for c in ("F", "W", "S")
            ]
        )  # fmt: skip
    )
    pb = pm.group_by("player_id").agg(
        ((pl.col("b") * pl.col("n")).sum() / pl.col("n").sum()).alias("pcoe_b")
    )
    d = pb.join(h, on="player_id", how="inner")
    return {
        c: {"rho": float(spearmanr(d["pcoe_b"], d[c]).statistic), "n_players": d.height}
        for c in ("F", "W", "S")
    }


def team_level(rows: pl.DataFrame, resid: np.ndarray, cfg: Config) -> dict:
    t = (
        rows.with_columns(pl.Series("e", resid))
        .group_by("match_id", "team_id")
        .agg(pl.col("e").mean().alias("team_pcoe"), pl.len().alias("units"))
        .join(conceded(cfg), on=["match_id", "team_id"], how="inner")
    )
    rng = np.random.default_rng(int(cfg.engage.seed))
    teams = np.array(sorted(t["team_id"].unique().to_list()))
    out = {}
    for y in ("shots_per90", "goals_per90"):
        rho = float(spearmanr(t["team_pcoe"], t[y]).statistic)
        boots = []
        for _ in range(int(cfg.engage.bootstrap_reps)):
            b = pl.concat([t.filter(pl.col("team_id") == tm)
                           for tm in rng.choice(teams, teams.size, replace=True)])  # fmt: skip
            if b.height > 3:
                boots.append(spearmanr(b["team_pcoe"], b[y]).statistic)
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        out[y] = {"rho": rho, "lo": float(lo), "hi": float(hi), "n": t.height}
    return out


def face_validity(pm: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Extremes on (c) among players with >= 2 qualifying matches; CIs over their matches."""
    top_n = int(cfg.engage.pcoe.top_n)
    rng = np.random.default_rng(int(cfg.engage.seed))
    per = (
        pm.group_by("player_id")
        .agg(
            pl.len().alias("matches"),
            pl.col("n").sum().alias("units"),
            ((pl.col("c") * pl.col("n")).sum() / pl.col("n").sum()).alias("pcoe_c"),
            pl.col("position_group").mode().first(),
            pl.col("c"),
            pl.col("n").alias("ns"),
        )
        .filter(pl.col("matches") >= 2)
        .sort("pcoe_c")
    )
    pick = pl.concat([per.head(top_n), per.tail(top_n)])
    lo, hi = [], []
    for c, n in zip(pick["c"].to_list(), pick["ns"].to_list(), strict=True):
        c, n = np.asarray(c), np.asarray(n, float)
        b = [np.average(c[i], weights=n[i]) for i in
             (rng.integers(0, c.size, c.size) for _ in range(1000))]  # fmt: skip
        q = np.percentile(b, [2.5, 97.5])
        lo.append(float(q[0]))
        hi.append(float(q[1]))
    return pick.select("player_id", "position_group", "matches", "units", "pcoe_c").with_columns(
        pl.Series("lo", lo), pl.Series("hi", hi)
    )


# --------------------------------------------------------------------------- report


def report(res: dict, fv: pl.DataFrame, cfg: Config) -> str:
    t1, v = res["t1"], res["verdict"]
    rows = []
    for k in VARIANTS:
        r = t1[k]
        rows.append(f"| {LABELS[k]} | {r['n']} | {r['r_half']:+.3f} | **{r['r_full']:+.3f}** "
                    f"[{r['r_full_lo']:+.3f}, {r['r_full_hi']:+.3f}] | {r['random_mean']:+.3f} | "
                    f"{r['units_per_player_median']:.0f} | {r['lengthening_for_0_8']:.1f} | "
                    f"{'pass' if r['passes'] else 'fail'} |")  # fmt: skip
    arm_rows = []
    for name, a in res["arms"].items():
        arm_rows.append(f"| {name} | {a['b']['r_full']:+.3f} [{a['b']['r_full_lo']:+.3f}, "
                        f"{a['b']['r_full_hi']:+.3f}] ({a['b']['n']}) | {a['c']['r_full']:+.3f} "
                        f"[{a['c']['r_full_lo']:+.3f}, {a['c']['r_full_hi']:+.3f}] ({a['c']['n']}) |")  # fmt: skip
    ic, pos, ov, tl = res["icc"]["point"], res["positions"], res["habits"], res["team_level"]
    icb = res["icc"]["bootstrap"]
    pm_stats = res["player_matches"]
    lines = [
        "# Phase 7e results — progress conceded over expected (PCOE)",
        "",
        "Generated by `scripts/pcoe_eval.py` from the pre-registered plan "
        "(`docs/phase7e_analysis_plan.md`, committed `0e88e7d` before this code existed). "
        "PCOE > 0 means the defender's carriers got further than the situation predicts (worse).",
        "",
        "## Verdict",
        "",
        f"- **{v['verdict']}** — {v['action']}.",
        f"- Position removed (b): {'pass' if v['b_passes'] else 'fail'}; position + team-match "
        f"removed (c): {'pass' if v['c_passes'] else 'fail'}.",
        "",
        "## Sample",
        "",
        f"{res['units']:,} engagement units; {pm_stats['qualifying']:,} qualifying player-matches "
        f"(>= {cfg.engage.min_units} units; median {pm_stats['median_units']:.0f} units); "
        f"{pm_stats['players']} players, {pm_stats['multi']} with >= 2 qualifying matches. "
        f"SD of PCOE across player-matches {pm_stats['sd_a']:.2f} m; mean sampling SD of a "
        f"player-match mean {pm_stats['sampling_sd']:.2f} m.",
        "",
        "## T1 — is PCOE a trait? (across-match split-half)",
        "",
        "| variant | players | r_half | r_full [95 % CI] | random halvings | units per player | "
        "x length for 0.8 | rule |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "## Arms (none decides)",
        "",
        "| arm | r_full (b) [95 % CI] (players) | r_full (c) [95 % CI] (players) |",
        "|---|---|---|",
        *arm_rows,
        "",
        "## Descriptive",
        "",
        f"- **ICC** (players within teams, raw PCOE): player {ic.get('icc_player', float('nan')):.3f}, "
        f"team {ic.get('icc_team', float('nan')):.3f} (team bootstrap player ICC "
        f"[{icb.get('icc_player_lo', float('nan')):.3f}, {icb.get('icc_player_hi', float('nan')):.3f}]).",
        f"- **Position groups:** Kruskal-Wallis H {pos['H']:.1f}, p {pos['p']:.3g}, epsilon² "
        f"{pos['eps2']:.3f}. Weighted means (m): "
        + ", ".join(f"{g} {m:+.2f}" for g, m in sorted(pos["weighted_mean_by_group"].items()))
        + ".",
        "- **Overlap with body habits** (players, position removed, Spearman): "
        + ", ".join(f"{k} {d['rho']:+.3f}" for k, d in ov.items())
        + f" ({next(iter(ov.values()))['n_players']} players).",
        "- **Team level** (team-matches): team PCOE vs shots conceded per 90 "
        f"{tl['shots_per90']['rho']:+.3f} [{tl['shots_per90']['lo']:+.3f}, "
        f"{tl['shots_per90']['hi']:+.3f}], vs goals per 90 {tl['goals_per90']['rho']:+.3f} "
        f"[{tl['goals_per90']['lo']:+.3f}, {tl['goals_per90']['hi']:+.3f}] (n {tl['shots_per90']['n']}).",
        "",
        f"### Face validity: the {cfg.engage.pcoe.top_n} most and least favourable on (c)",
        "",
        "A check on spread, not a ranking: the CIs are over each player's matches.",
        "",
        md(fv, 2),
        "",
    ]
    return "\n".join(lines) + "\n"


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    e = cfg.engage
    out_dir = cfg.paths.outputs_root / "phase7e"
    out_dir.mkdir(parents=True, exist_ok=True)
    order = match_order(cfg)
    units = scan(cfg.paths.derived_root, "engagements").collect()
    base = primary_units(units, cfg)
    rows = payoff.analysis_rows(base)
    resid = payoff.residuals(rows, cfg)
    pm = player_matches(rows, resid, int(e.min_units))
    pm.write_parquet(out_dir / "player_matches.parquet")
    sampling = rows.with_columns(pl.Series("e", resid)).group_by("match_id", "player_id").agg(
        (pl.col("e").std() / pl.len().sqrt()).alias("se"), pl.len().alias("n")
    ).filter(pl.col("n") >= int(e.min_units))  # fmt: skip
    res: dict = {
        "units": rows.height,
        "player_matches": {
            "qualifying": pm.height,
            "median_units": float(pm["n"].median()),
            "players": pm["player_id"].n_unique(),
            "multi": int((pm.group_by("player_id").len()["len"] >= 2).sum()),
            "sd_a": float(pm["a"].std()),
            "sampling_sd": float(sampling["se"].mean()),
        },
    }
    res["t1"] = trait(pm, cfg, order)
    res["verdict"] = verdict(res["t1"])
    log_stage(cfg.paths.outputs_root / "logs", "pcoe_eval", "t1", verdict=res["verdict"]["verdict"])

    arms = {}
    for h in e.horizon_arms_s:
        col = f"progress_{h:g}s_m"
        arms[f"horizon {h:g} s"] = run_variant(payoff.analysis_rows(base, (col,)), cfg, order,
                                               col, 1.0, int(e.min_units))  # fmt: skip
    hit = rows.with_columns(
        (pl.col("progress_m") >= float(e.progress_threshold_m)).cast(pl.Float64).alias("hit")
    )
    arms[f"binary: progress >= {e.progress_threshold_m:g} m"] = run_variant(
        hit, cfg, order, "hit", 1.0, int(e.min_units)
    )
    arms["subtype other included"] = run_variant(
        payoff.analysis_rows(primary_units(units, cfg, True)), cfg, order, "progress_m", 1.0,
        int(e.min_units),
    )  # fmt: skip
    lost = rows.with_columns(pl.col("lost_3s").cast(pl.Float64).alias("lost"))
    arms["lost within 3 s over expected (sign reversed)"] = run_variant(
        lost, cfg, order, "lost", -1.0, int(e.min_units)
    )
    for m in e.pcoe.min_units_arms:
        arms[f"min_units {m}"] = run_variant(rows, cfg, order, "progress_m", 1.0, int(m))
    res["arms"] = arms

    res["icc"] = icc_block(pm, cfg)
    res["positions"] = positions(pm)
    res["habits"] = habit_overlap(pm, cfg)
    res["team_level"] = team_level(rows, resid, cfg)
    fv = face_validity(pm, cfg)
    fv.write_parquet(out_dir / "face_validity.parquet")
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    REPORT.write_text(report(res, fv, cfg), encoding="utf-8", newline="\n")
    log_stage(
        cfg.paths.outputs_root / "logs", "pcoe_eval", "done", verdict=res["verdict"]["verdict"]
    )


if __name__ == "__main__":
    app()
