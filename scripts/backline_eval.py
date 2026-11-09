"""Phase 7m: the back line, as pre-registered.

    uv run python -m scripts.backline_eval --config configs/paths.yaml

Runs `docs/phase7m_analysis_plan.md`: the danger gate (G1), power first, the team trait (T1), the link to shots
conceded in other matches (T2), shape and the chance of a break with the attacking-line control (T3), the
within-line share of each defender with the mirrored control (T4), the arms and the three ladders.
Writes `docs/phase7m_results.md` and `outputs/phase7m/results.json`.

Needs `build_backline`.
"""

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer
from scipy.stats import spearmanr

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.runtime.logging import log_stage
from bodyshadow.shadow import payoff
from bodyshadow.shadow.payoff import cluster_codes, cluster_weights, rcs_basis, rcs_knots
from scripts.ioe_eval import t1
from scripts.validate import match_order

app = typer.Typer(add_completion=False)
REPORT = Path("docs/phase7m_results.md")
SHAPES = ("stagger_m", "max_gap_m", "to_mid_m", "height_m")
COACHED = ("stagger_m", "max_gap_m", "to_mid_m")
BONFERRONI_LEVEL = 100.0 / 3.0 * 0.05 / 2.0  # the lower tail of a 98.33 % interval, in percent


def irls(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, start: np.ndarray | None = None, iters: int = 25) -> np.ndarray:  # fmt: skip
    """Weighted logistic regression by Newton steps, with a very small ridge for stability."""
    w = np.ones(y.size) if w is None else w
    b = np.zeros(X.shape[1]) if start is None else start.copy()
    ridge = 1e-6 * np.eye(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        v = w * np.clip(p * (1.0 - p), 1e-9, None)
        step = np.linalg.solve((X * v[:, None]).T @ X + ridge, X.T @ (w * (y - p)) - ridge @ b)
        b = b + step
        if np.abs(step).max() < 1e-6:
            break
    return b


def _standard(m: np.ndarray) -> np.ndarray:
    s = m.std(axis=0)
    return (m - m.mean(axis=0)) / np.where(s > 0, s, 1.0)


class Situation:
    """§3: splines of ball depth and |ball y| and their product; knots from the rows it was built on."""

    def __init__(self, d: pl.DataFrame, cfg: Config):
        b = cfg.backline
        self.k1 = rcs_knots(d["ball_depth_m"].to_numpy(), int(b.spline_df_depth))
        self.k2 = rcs_knots(d["ball_y_abs_m"].to_numpy(), int(b.spline_df_y))

    def matrix(self, d: pl.DataFrame) -> np.ndarray:
        x1, x2 = d["ball_depth_m"].cast(pl.Float64).to_numpy(), d["ball_y_abs_m"].cast(pl.Float64).to_numpy()  # fmt: skip
        return np.column_stack([np.ones(d.height), rcs_basis(x1, self.k1), rcs_basis(x2, self.k2), x1 * x2])  # fmt: skip


def scaled(X: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Standardise all but the intercept with `ref`'s means and SDs."""
    m, s = ref.mean(axis=0), ref.std(axis=0)
    s = np.where(s > 0, s, 1.0)
    out = (X - m) / s
    out[:, 0] = 1.0
    return out


def expected(d: pl.DataFrame, col: str, cfg: Config) -> np.ndarray:
    """Leave-one-match-out probability of `col` given the situation only."""
    out = np.zeros(d.height)
    ids = d["match_id"].to_numpy()
    y = d[col].cast(pl.Float64).to_numpy()
    for m in np.unique(ids):
        train = ids != m
        sit = Situation(d.filter(pl.Series(train)), cfg)
        A, B = sit.matrix(d.filter(pl.Series(train))), sit.matrix(d.filter(pl.Series(~train)))
        b = irls(scaled(A, A), y[train])
        out[~train] = 1.0 / (1.0 + np.exp(-(scaled(B, A) @ b)))
    return out


def bootstrap_or(d: pl.DataFrame, X: np.ndarray, y: np.ndarray, columns: list[int], cfg: Config) -> np.ndarray:  # fmt: skip
    """Possession bootstrap of the coefficients at `columns`, warm-started from the full fit."""
    s = cfg.backline
    codes, strata = cluster_codes(d)
    W = cluster_weights(strata, int(s.bootstrap_reps), int(s.seed))
    full = irls(X, y)
    out = np.empty((W.shape[0], len(columns)))
    for i in range(W.shape[0]):
        out[i] = irls(X, y, W[i][codes], start=full, iters=8)[columns]
    return out


def g1_test(d: pl.DataFrame, cfg: Config) -> dict:
    """§4: does a break go with a shot, given the situation?"""
    sit = Situation(d, cfg)
    A = sit.matrix(d)
    X = np.column_stack([scaled(A, A), d["break_5s"].cast(pl.Float64).to_numpy()])
    y = d["shot_10s"].cast(pl.Float64).to_numpy()
    est = float(irls(X, y)[-1])
    vals = bootstrap_or(d, X, y, [X.shape[1] - 1], cfg)[:, 0]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    brk = d["break_5s"].to_numpy()
    return {
        "n": d.height, "breaks": int(brk.sum()), "shots": int(y.sum()), "odds_ratio": float(np.exp(est)), "lo95": float(np.exp(lo)), "hi95": float(np.exp(hi)), "passes": bool(lo > 0),
        "shot_rate_after_break": float(y[brk].mean()) if brk.any() else float("nan"), "shot_rate_otherwise": float(y[~brk].mean()),
    }  # fmt: skip


def team_matches(d: pl.DataFrame, e: np.ndarray, col: str, cfg: Config) -> pl.DataFrame:
    """Per team-match: LBOE, and with the opponent's mean over its other matches removed (§4)."""
    y = d[col].cast(pl.Float64).to_numpy()
    tm = (
        d.with_columns(pl.Series("_v", 100.0 * (y - e)), pl.col("shot_10s").cast(pl.Float64).alias("_s"))
        .group_by("match_id", "team_id", "attacking_team_id")
        .agg(pl.len().alias("n"), pl.col("_v").mean().alias("a"), (pl.col("_s").mean() * 100.0).alias("shots"))
        .filter(pl.col("n") >= int(cfg.backline.min_team_moments))
        .sort("match_id", "team_id")
    )  # fmt: skip
    rows = list(tm.select("match_id", "attacking_team_id", "a", "n").iter_rows())
    b = []
    for m, opp, a, _ in rows:
        other = [(v, w) for mm, o, v, w in rows if o == opp and mm != m]
        if other:
            vals, wts = zip(*other, strict=True)
            b.append(a - float(np.average(vals, weights=wts)))
        else:
            b.append(None)
    return tm.with_columns(
        pl.Series("b", b, dtype=pl.Float64), pl.col("team_id").alias("player_id")
    )


def run_t1(pm: pl.DataFrame, variant: str, cfg: Config, order: dict) -> dict:
    return t1(pm.filter(pl.col(variant).is_not_null()), cfg, order, variant, int(cfg.backline.bootstrap_reps), 0)  # fmt: skip


def power_t1(pm: pl.DataFrame, variant: str, cfg: Config, order: dict) -> dict:
    pw = cfg.backline.power
    pm = pm.filter(pl.col(variant).is_not_null())
    rng = np.random.default_rng(int(cfg.backline.seed) + 1)
    sd = float(pm[variant].std())
    uniq, codes = np.unique(pm["player_id"].to_numpy(), return_inverse=True)
    base = pm[variant].to_numpy()
    out = {}
    for s in pw["shifts_sd"]:
        hits = 0
        for _ in range(int(pw["reps"])):
            sim = pm.with_columns(
                pl.Series(variant, base + rng.normal(0.0, float(s) * sd, uniq.size)[codes])
            )
            hits += t1(sim, cfg, order, variant, int(pw["bootstrap_reps"]), 0)["passes"]
        out[float(s)] = hits / int(pw["reps"])
    return out


def t2_test(tm: pl.DataFrame, cfg: Config) -> dict:
    """LBOE from a team's other matches against shots in the held-out match (§4)."""
    rows = list(tm.select("match_id", "player_id", "a", "n", "shots").iter_rows())
    out = []
    for m, t, _, _, sh in rows:
        other = [(a, w) for mm, tt, a, w, _ in rows if tt == t and mm != m]
        if other:
            vals, wts = zip(*other, strict=True)
            out.append((t, float(np.average(vals, weights=wts)), sh))
    ids, x, y = (np.asarray(c, np.float64) for c in zip(*out, strict=True))
    uniq = np.unique(ids)
    members = [np.flatnonzero(ids == u) for u in uniq]
    rng = np.random.default_rng(int(cfg.backline.seed))
    vals = []
    for _ in range(int(cfg.backline.bootstrap_reps)):
        i = np.concatenate([members[j] for j in rng.integers(0, uniq.size, uniq.size)])
        if x[i].std() > 0 and y[i].std() > 0:
            vals.append(np.corrcoef(x[i], y[i])[0, 1])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    r = float(np.corrcoef(x, y)[0, 1])
    return {"r": r, "lo95": float(lo), "hi95": float(hi), "n_rows": x.size, "n_teams": int(uniq.size), "mdc": payoff.h2_mdc(int(uniq.size)), "positive": bool(r > 0 and lo > 0)}  # fmt: skip


def t3_test(d: pl.DataFrame, cols: tuple[str, ...], cfg: Config) -> dict:
    """§4: odds ratio per SD of each shape measure, with the 98.33 % interval."""
    d = d.drop_nulls(list(cols))
    sit = Situation(d, cfg)
    A = sit.matrix(d)
    teams = d.select(pl.col("team_id").cast(pl.String)).to_dummies(drop_first=True).to_numpy().astype(np.float64)  # fmt: skip
    z = _standard(d.select(list(cols)).cast(pl.Float64).to_numpy())
    X = np.column_stack([scaled(A, A), _standard(teams), z])
    y = d["break_5s"].cast(pl.Float64).to_numpy()
    idx = list(range(X.shape[1] - len(cols), X.shape[1]))
    full = irls(X, y)[idx]
    boot = bootstrap_or(d, X, y, idx, cfg)
    res = {"n": d.height, "events": int(y.sum())}
    for j, c in enumerate(cols):
        lo, hi = np.percentile(boot[:, j], [BONFERRONI_LEVEL, 100.0 - BONFERRONI_LEVEL])
        res[c] = {"odds_ratio": float(np.exp(full[j])), "lo": float(np.exp(lo)), "hi": float(np.exp(hi)), "above_one": bool(lo > 0)}  # fmt: skip
    return res


def within_line(d: pl.DataFrame, brk: pl.DataFrame, exposure_id: str, break_id: str, roster: pl.DataFrame, cfg: Config) -> pl.DataFrame:  # fmt: skip
    """§4: per (match, defender), breaks over the team-match's breaks shared by exposure, per 100 moments."""
    exp = d.group_by("match_id", "team_id", exposure_id).agg(pl.len().alias("n")).rename({exposure_id: "player_id"})  # fmt: skip
    total = exp.group_by("match_id", "team_id").agg(pl.col("n").sum().alias("all_n"))
    n_breaks = brk.group_by("match_id", "team_id").agg(pl.len().alias("all_breaks"))
    own = brk.group_by("match_id", "team_id", break_id).agg(pl.len().alias("breaks")).rename({break_id: "player_id"})  # fmt: skip
    pm = (
        exp.join(total, on=["match_id", "team_id"])
        .join(n_breaks, on=["match_id", "team_id"], how="left")
        .join(own, on=["match_id", "team_id", "player_id"], how="left")
        .with_columns(pl.col("all_breaks").fill_null(0), pl.col("breaks").fill_null(0))
        .with_columns((100.0 * (pl.col("breaks") - pl.col("all_breaks") * pl.col("n") / pl.col("all_n")) / pl.col("n")).alias("a"))
        .filter(pl.col("n") >= int(cfg.backline.min_exposure))
        .join(roster, on=["match_id", "player_id"], how="left")
    )  # fmt: skip
    return centred(pm)


def centred(pm: pl.DataFrame) -> pl.DataFrame:
    """Variant (b): position group removed, weighted by exposure."""
    w = pl.col("n")
    return pm.with_columns(pl.col("position_group").fill_null("unknown")).with_columns(
        (pl.col("a") - (pl.col("a") * w).sum().over("position_group") / w.sum().over("position_group")).alias("b")
    )  # fmt: skip


def verdicts(res: dict, cfg: Config) -> dict:
    """The three §5 ladders; first matching row wins in each."""
    pw = cfg.backline.power
    shift, gate = float(pw["gate_shift_sd"]), float(pw["gate"])
    if not res["g1"]["passes"]:
        return {"team": "detector_invalid", "shape": {}, "individual": "detector_invalid"}
    t = res["t1"]["b"]
    if not t["passes"]:
        team = (
            "team_not_stable_underpowered" if res["power_team"][shift] < gate else "team_not_stable"
        )
    else:
        team = "team_metric_candidate" if res["t2"]["positive"] else "team_stable_no_link"
    shape = {}
    for c in COACHED:
        real, ctrl = res["t3"][c], res["t3_control"][f"att_{c}"]
        shape[c] = (
            "not_supported"
            if not real["above_one"]
            else ("not_specific" if ctrl["above_one"] else "supported")
        )
    i = res["t4"]["b"]
    if not i["passes"]:
        ind = (
            "individual_not_stable_underpowered"
            if res["power_individual"][shift] < gate
            else "individual_not_stable"
        )
    elif res["t4_control"]["b"]["passes"] and res["t4_control"]["b"]["r_full"] >= i["r_full"]:
        ind = "role_artefact"
    else:
        ind = "individual_candidate"
    return {"team": team, "shape": shape, "individual": ind}  # fmt: skip


TEAM = {
    "detector_invalid": "**The break detector failed its gate:** a break does not go with more shots, so nothing built on it can be read.",
    "team_not_stable": "**Not a stable team property at this data scale.**",
    "team_not_stable_underpowered": "**Stability not shown, and the test is underpowered:** this says little either way.",
    "team_stable_no_link": "**A stable team property, with no shown link to shots conceded in other matches.**",
    "team_metric_candidate": "**A team metric candidate:** stable beyond the opponent, and it goes with shots conceded in other matches. Propose it to the user.",
}
INDIVIDUAL = {
    "detector_invalid": "Not assessed.",
    "individual_not_stable": "**Not a stable property of the defender at this data scale.**",
    "individual_not_stable_underpowered": "**Stability not shown, and the test is underpowered:** this says little either way.",
    "role_artefact": "**Stable, but the mirrored control is at least as stable:** it follows the role, not the defender.",
    "individual_candidate": "**An individual candidate, not validated against an outcome.** Propose it to the user.",
}


def t1_row(name: str, t: dict) -> str:
    return f"| {name} | {t['n']} | {t['r_full']:+.2f} | [{t['lo95']:+.2f}, {t['hi95']:+.2f}] | {t['p_lo_one_sided']:+.2f} | {t['passes']} | {t['matches_needed_0_8']:.0f} |"


def report(res: dict, cfg: Config) -> str:
    v, g = res["verdicts"], res["g1"]
    head = f"""# Phase 7m results: the back line

2D tracking only, all 20 matches. Pre-registration: `docs/phase7m_analysis_plan.md`.

**Team:** {TEAM[v["team"]]}

**Individual, inside the line:** {INDIVIDUAL[v["individual"]]}

## What was measured

{res["funnel"]["frames"]:,} defending frames (5 Hz); a usable line on {res["funnel"]["line_share"]:.1%} of them; every line player detected on {res["funnel"]["measured_share"]:.1%}. {res["funnel"]["moments"]:,} moments (1 Hz, whole line detected), {res["funnel"]["breaks"]:,} line breaks, {res["funnel"]["team_matches"]} team-matches, {res["funnel"]["teams"]} teams.

**Selection.** Shape can be measured only when the whole line is detected, which favours moments the camera covers.

## G1: is a break dangerous?

Shots follow within 10 s on {g["shot_rate_after_break"]:.1%} of moments before a break, against {g["shot_rate_otherwise"]:.1%} otherwise. Odds ratio given the situation {g["odds_ratio"]:.2f} [{g["lo95"]:.2f}, {g["hi95"]:.2f}]. Passes: {g["passes"]}.
"""
    if not g["passes"]:
        return head + "\nThe plan ends the phase at a failed G1.\n"
    t, c, t2, p1, p2 = (
        res["t1"],
        res["t4_control"],
        res["t2"],
        res["power_team"],
        res["power_individual"],
    )
    power = "\n".join(f"| {k:.2f} | {p1[k]:.2f} | {p2[k]:.2f} |" for k in p1)
    hdr = "| Measure | Units | r_full | 95 % CI | 5th percentile | Passes | Matches for 0.8 |\n|---|---|---|---|---|---|---|"
    a, d1 = res["arms"], res["d1"]

    def shape_rows(key: str, prefix: str, control: bool) -> str:
        x = res[key]
        out = []
        for col in SHAPES:
            r = x[prefix + col]
            tag = "" if control else f" {v['shape'].get(col, 'reported only')}"
            out.append(f"| {col} | {r['odds_ratio']:.2f} | [{r['lo']:.2f}, {r['hi']:.2f}] |{tag} |")
        return "\n".join(out)

    return (
        head
        + f"""
## Power (written before T1 and T4)

Added effect in SDs. The 0 row is the real data passing or failing.

| SD | Team (b) | Individual (b) |
|---|---|---|
{power}

## T1: is it a team property? ({res["funnel"]["team_matches"]} team-matches)

{hdr}
{t1_row("LBOE raw", t["a"])}
{t1_row("**LBOE, opponent removed (decides)**", t["b"])}

## T2: does it go with conceding shots in other matches?

r = {t2["r"]:+.2f} [{t2["lo95"]:+.2f}, {t2["hi95"]:+.2f}], {t2["n_rows"]} team-matches, {t2["n_teams"]} teams. Minimum detectable |r| at 80 % power: {t2["mdc"]:.2f}. Positive: {t2["positive"]}.

## T3: does shape change the chance of a break?

Odds ratio per SD, given the situation and the team, {res["t3"]["n"]:,} moments, {res["t3"]["events"]:,} with a break; 98.33 % intervals.

| Measure | Odds ratio | Interval | Outcome |
|---|---|---|---|
{shape_rows("t3", "", False)}

Negative control: the **attacking** team's own back line at the same moment ({res["t3_control"]["n"]:,} moments).

| Measure | Odds ratio | Interval |
|---|---|---|
{shape_rows("t3_control", "att_", True)}

## T4: inside the line

{hdr}
{t1_row("Share of breaks, raw", res["t4"]["a"])}
{t1_row("**Share of breaks, position removed (decides)**", res["t4"]["b"])}
{t1_row("Mirrored control, position removed", c["b"])}

{res["t4_n"]} defender-matches with at least {int(cfg.backline.min_exposure)} moments nearest the ball's channel; {res["t4_breaks_median"]:.0f} breaks attributed per defender-match at the median.

## Arms (none decides)

{hdr}
{t1_row("LBOE opponent removed, 3 detected", a["detected3"]["b"])}
{t1_row("Margin 0 m", a["m0"]["b"])}
{t1_row("Margin 3 m", a["m3"]["b"])}
{t1_row("Window 3 s", a["w3"]["b"])}
{t1_row("Window 8 s", a["w8"]["b"])}
{t1_row("Line keeping, position removed", a["keeping"])}

## D1, post hoc, deciding nothing: the 3-detected arm

Written to the plan's Deviations after seeing the results and before running this. That arm is the only team version of six to pass, on 12 teams, and its interval reaches almost to 0.

Link to shots conceded in other matches: r = {d1["t2_detected3"]["r"]:+.2f} [{d1["t2_detected3"]["lo95"]:+.2f}, {d1["t2_detected3"]["hi95"]:+.2f}], {d1["t2_detected3"]["n_rows"]} team-matches, {d1["t2_detected3"]["n_teams"]} teams.

Camera coverage: Spearman of the team-match's LBOE with the share of its moments with the whole line detected {d1["rho_lboe_detection"]:+.2f}, {d1["n"]} team-matches (share p10 / p90 {d1["measured_share_p10_p90"][0]:.0%} / {d1["measured_share_p10_p90"][1]:.0%}).

**Height and stagger are partly built in.** A break is defined against the line's deepest player. At a given ball position, a higher line is closer to being passed, and a staggered line has a deeper last man, so `height_m` and `stagger_m` are tied to the break rule. Neither supports a coaching claim.
"""
    )


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    out, root = cfg.paths.outputs_root / "phase7m", cfg.paths.derived_root
    out.mkdir(parents=True, exist_ok=True)
    order = match_order(cfg)
    every = scan(root, "backline_moments").collect()
    brk = scan(root, "backline_breaks").collect()
    d = every.filter(pl.col("measured"))
    roster = scan(cfg.paths.parquet_root, "players").select("match_id", "player_id", pl.col("position_group").cast(pl.String)).collect()  # fmt: skip
    funnels = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "funnel").glob("*.json"))]  # fmt: skip
    teams = [x for f in funnels for x in f.values()]
    frames = sum(x["frames"] for x in teams)
    res: dict = {"g1": g1_test(d, cfg)}
    e = expected(d, "break_5s", cfg)
    tm = team_matches(d, e, "break_5s", cfg)
    res["funnel"] = {"frames": frames, "line_share": sum(x["line_frames"] for x in teams) / frames, "measured_share": sum(x["measured_frames"] for x in teams) / frames,
                     "moments": d.height, "breaks": brk.height, "team_matches": tm.height, "teams": tm["team_id"].n_unique()}  # fmt: skip
    if res["g1"]["passes"]:
        pm_team = tm.with_columns(pl.col("n").cast(pl.Float64))
        res["power_team"] = power_t1(pm_team, "b", cfg, order)
        res["t1"] = {v: run_t1(pm_team, v, cfg, order) for v in ("a", "b")}
        res["t2"] = t2_test(tm, cfg)
        res["t3"] = t3_test(d, SHAPES, cfg)
        res["t3_control"] = t3_test(d, tuple(f"att_{c}" for c in SHAPES), cfg)
        wl = within_line(d, brk, "nearest_id", "responsible_id", roster, cfg)
        res["t4_n"], res["t4_breaks_median"] = wl.height, float(wl["breaks"].median())
        res["power_individual"] = power_t1(wl, "b", cfg, order)
        res["t4"] = {v: run_t1(wl, v, cfg, order) for v in ("a", "b")}
        res["t4_control"] = {v: run_t1(within_line(d, brk, "nearest_mirror_id", "mirror_id", roster, cfg), v, cfg, order) for v in ("a", "b")}  # fmt: skip
        arm = {}
        for name, rows, col in (("detected3", every, "break_5s"), ("m0", d, "break_5s_m0"), ("m3", d, "break_5s_m3"), ("w3", d, "break_3s"), ("w8", d, "break_8s")):  # fmt: skip
            pm = team_matches(rows, expected(rows, col, cfg), col, cfg).with_columns(pl.col("n").cast(pl.Float64))  # fmt: skip
            arm[name] = {"b": run_t1(pm, "b", cfg, order)}
        keep = pl.read_parquet(out / "line_keeping" / "*.parquet").join(roster, on=["match_id", "player_id"], how="left").rename({"line_dev_m": "a"}).with_columns(pl.col("a").cast(pl.Float64), pl.col("n").cast(pl.Float64))  # fmt: skip
        arm["keeping"] = run_t1(centred(keep), "b", cfg, order)
        res["arms"] = arm
        tm3 = team_matches(every, expected(every, "break_5s", cfg), "break_5s", cfg)
        share = every.group_by("match_id", "team_id").agg(pl.col("measured").cast(pl.Float64).mean().alias("measured_share"))  # fmt: skip
        j = tm3.join(share, on=["match_id", "team_id"])
        res["d1"] = {
            "t2_detected3": t2_test(tm3, cfg),
            "rho_lboe_detection": float(spearmanr(j["a"], j["measured_share"]).statistic),
            "n": j.height,
            "measured_share_p10_p90": [float(j["measured_share"].quantile(q)) for q in (0.1, 0.9)],
        }
    res["verdicts"] = verdicts(res, cfg)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    REPORT.write_text(report(res, cfg), encoding="utf-8", newline="\n")
    log_stage(cfg.paths.outputs_root / "logs", "backline_eval", "done", team=res["verdicts"]["team"], individual=res["verdicts"]["individual"])  # fmt: skip


if __name__ == "__main__":
    app()
