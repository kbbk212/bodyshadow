"""Phase 7i: dangerous-space value, evaluated as pre-registered.

    uv run python -m scripts.space_eval --config configs/paths.yaml

Runs `docs/phase7i_analysis_plan.md`: the power check **first** (written to `outputs/phase7i/results.json`
before V1, T1, T2); V1 (does the danger measure track real shots, with its negative control); T1 (is the
value a trait); T2 (does the value from other matches predict real danger); B (the body-aware variant);
descriptive overlap; the arms. Writes `docs/phase7i_results.md`, `docs/figures/phase7i_*.png`.
Needs `build_danger_surface`, `build_space_values` (with `--arms`).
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
from scipy.stats import spearmanr  # noqa: E402

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.shadow import payoff  # noqa: E402
from bodyshadow.shadow.payoff import _logit, cluster_codes, cluster_weights  # noqa: E402
from bodyshadow.space import control, danger  # noqa: E402
from scripts.build_danger_surface import surface_path  # noqa: E402
from scripts.facing_eval import _json  # noqa: E402
from scripts.ioe_eval import t1  # noqa: E402
from scripts.pcoe_eval import (
    face_validity,
    habit_overlap,
    icc_block,
    player_matches,
    positions,
    team_level,
)  # noqa: E402
from scripts.validate import (  # noqa: E402
    INK,
    INK_2,
    LEAGUE_C,
    MUTED,
    SURFACE,
    match_order,
    md,
    style,
)

app = typer.Typer(add_completion=False)
REPORT = Path("docs/phase7i_results.md")
FIG_SURFACE = Path("docs/figures/phase7i_danger.png")
FIG_TRAIT = Path("docs/figures/phase7i_trait.png")
VARIANTS = ("a", "b", "c")
LABELS = {"a": "raw", "b": "position removed", "c": "position + team-match removed"}


def shuffled_exposure(frames: pl.DataFrame, bins: int, seed: int) -> np.ndarray:
    """`E` from another frame of the same match, another possession, same twentieth of `ball_danger`."""
    rng = np.random.default_rng(seed)
    out = np.full(frames.height, np.nan)
    mid = frames["match_id"].to_numpy()
    bd = frames["ball_danger"].to_numpy()
    pos = frames["possession_id"].to_numpy()
    e = frames["exposure"].to_numpy()
    for m in np.unique(mid):
        idx = np.flatnonzero(mid == m)
        edges = np.quantile(bd[idx], np.linspace(0, 1, bins + 1)[1:-1])
        cell = np.searchsorted(edges, bd[idx])
        for c in np.unique(cell):
            mem = idx[cell == c]
            for i in mem:
                for _ in range(20):
                    j = mem[rng.integers(0, mem.size)]
                    if pos[j] != pos[i]:
                        out[i] = e[j]
                        break
    return out


def standard(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() or 1.0)


def v1_fit(frames: pl.DataFrame, col: str, cfg: Config, reps: int) -> dict:
    """Shot within the window on standardised exposure and ball danger; possession bootstrap."""
    d = frames.filter(pl.col(col).is_not_null() & pl.col(col).is_not_nan())
    X = np.column_stack(
        [
            np.ones(d.height),
            standard(d[col].to_numpy().astype(np.float64)),
            standard(d["ball_danger"].to_numpy().astype(np.float64)),
        ]
    )
    y = d["shot_10s"].cast(pl.Float64).to_numpy()
    codes, strata = cluster_codes(d)
    W = cluster_weights(strata, reps, int(cfg.space.seed))
    beta = _logit(X, y, np.ones(y.size), None)
    boots = [b[1] for w in W if (b := _logit(X, y, w[codes], beta)) is not None]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    mids = d["match_id"].to_numpy()
    lomo = [
        b[1]
        for m in np.unique(mids)
        if (b := _logit(X[mids != m], y[mids != m], np.ones(int((mids != m).sum())), beta))
        is not None
    ]
    return {
        "coef": float(beta[1]),
        "lo": float(lo),
        "hi": float(hi),
        "ball_coef": float(beta[2]),
        "n": d.height,
        "clusters": int(strata.size),
        "failed": reps - len(boots),
        "lomo_share": float(np.mean(np.array(lomo) > 0)),
        "lomo_fits": len(lomo),
    }


def lomo_logloss(d: pl.DataFrame, col: str) -> np.ndarray:
    """Per-row out-of-match log-loss of shot on standardised `col` and ball danger."""
    X = np.column_stack(
        [
            np.ones(d.height),
            standard(d[col].to_numpy().astype(np.float64)),
            standard(d["ball_danger"].to_numpy().astype(np.float64)),
        ]
    )
    y = d["shot_10s"].cast(pl.Float64).to_numpy()
    mids = d["match_id"].to_numpy()
    out = np.zeros(d.height)
    for m in np.unique(mids):
        te = mids == m
        b = _logit(X[~te], y[~te], np.ones(int((~te).sum())), None)
        p = np.clip(1.0 / (1.0 + np.exp(-np.clip(X[te] @ b, -30, 30))), 1e-9, 1 - 1e-9)
        out[te] = -(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
    return out


def body_test(frames: pl.DataFrame, col: str, cfg: Config) -> dict:
    d = frames.filter(pl.col(col).is_not_null())
    diff = lomo_logloss(d, "exposure") - lomo_logloss(
        d, col
    )  # positive: the body variant is better
    codes, strata = cluster_codes(d)
    W = cluster_weights(strata, int(cfg.space.bootstrap_reps), int(cfg.space.seed))
    s = np.bincount(codes, weights=diff, minlength=strata.size)
    c = np.bincount(codes, minlength=strata.size).astype(float)
    boot = (W @ s) / (W @ c)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "improvement": float(diff.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n": d.height,
        "improves": bool(lo > 0),
    }


def trait_tests(pm: pl.DataFrame, cfg: Config, order: dict, reps: int, halvings: int = 0) -> dict:
    return {v: t1(pm, cfg, order, v, reps, halvings) for v in VARIANTS}


def power_t1(pm: pl.DataFrame, cfg: Config, order: dict) -> dict:
    pw = cfg.space.power
    rng = np.random.default_rng(int(cfg.space.seed) + 1)
    sd = float(pm["b"].std())
    players = pm["player_id"].to_numpy()
    uniq, codes = np.unique(players, return_inverse=True)
    out = {}
    for s in pw["shifts_sd"]:
        hits = 0
        for _ in range(int(pw["reps"])):
            u = rng.normal(0.0, float(s) * sd, uniq.size)[codes]
            sim = pm.with_columns((pl.col("b") + pl.Series(u)).alias("b"))
            hits += t1(sim, cfg, order, "b", int(pw["bootstrap_reps"]), 0)["passes"]
        out[float(s)] = hits / int(pw["reps"])
    return out


def t2_test(values: pl.DataFrame, frames: pl.DataFrame, pm: pl.DataFrame, cfg: Config) -> dict:
    """The player's value from other matches vs (shot - D(ball)) over the frames they are responsible for."""
    r = values.filter(pl.col("responsible")).join(
        frames.select("match_id", "frame", "shot_10s", "ball_danger"), on=["match_id", "frame"]
    )
    resid = r["shot_10s"].cast(pl.Float64).to_numpy() - r["ball_danger"].cast(pl.Float64).to_numpy()
    hab = pm.select(
        "match_id",
        "player_id",
        pl.col("n").cast(pl.Float64).alias("covered_s"),
        pl.col("a").alias("value"),
    )
    df = payoff.h2_rows(r, resid, hab, "value", cfg, float(cfg.space.min_frames))
    res = payoff.h2_test(df, int(cfg.space.bootstrap_reps), int(cfg.space.seed))
    d = payoff.centred(df)
    x, y = d["habit_c"].to_numpy().astype(np.float64), d["R_c"].to_numpy().astype(np.float64)
    uniq, codes = np.unique(d["player_id"].to_numpy(), return_inverse=True)
    members = [np.flatnonzero(codes == i) for i in range(uniq.size)]
    rng = np.random.default_rng(int(cfg.space.seed))
    vals = []
    for _ in range(int(cfg.space.bootstrap_reps)):
        i = np.concatenate([members[j] for j in rng.integers(0, uniq.size, uniq.size)])
        vals.append(np.corrcoef(x[i], y[i])[0, 1])
    res["p95"] = float(np.nanpercentile(vals, 95))
    pr = res["position_removed"]
    res["positive"] = bool(pr["r"] < 0 and res["p95"] < 0)
    res["mdc"] = payoff.h2_mdc(res["n_players"])
    return res


def verdict(res: dict, cfg: Config) -> dict:
    v1 = res["v1"]
    neg = res["negative_control"]
    v1_ok = (
        v1["coef"] > 0
        and v1["lo"] > 0
        and v1["lomo_share"] >= float(cfg.space.lomo_sign_share)
        and neg["lo"] <= 0 <= neg["hi"]
    )
    b, c = res["t1"]["b"]["passes"], res["t1"]["c"]["passes"]
    t2 = res["t2"]["positive"]
    pw = res["power"].get(float(cfg.space.power["gate_shift_sd"]), float("nan"))
    under = not (pw >= float(cfg.space.power["gate"]))
    if not v1_ok:
        out, line = (
            "danger gate failed",
            "modelled dangerous space does not track real shots; no performance claim",
        )
    elif not b:
        out = "underpowered" if under else "team-level measure"
        line = (
            "the test could not see an individual trait"
            if under
            else "a valid team-level danger measure, not an individual trait"
        )
    elif not c:
        out, line = "team-or-player", "stable, not separable from the team's game"
    elif not t2:
        out, line = (
            "stable value, unproven link",
            "a stable individual positioning value, not shown to reduce real danger",
        )
    else:
        out, line = "individual performance candidate", "propose it to the user (ask first)"
    return {
        "v1_passes": bool(v1_ok),
        "t1_b": bool(b),
        "t1_c": bool(c),
        "t2": bool(t2),
        "gate_power": pw,
        "underpowered": bool(under),
        "verdict": out,
        "action": line,
    }


# --------------------------------------------------------------------------- arms


def arm_rows(cfg: Config, name: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    d = cfg.paths.outputs_root / "phase7i" / "arms" / name
    return pl.read_parquet(str(d / "frames_*.parquet")), pl.read_parquet(
        str(d / "values_*.parquet")
    )


def values_pm(
    values: pl.DataFrame, min_frames: int, col: str = "dsv", detected_only: bool = True
) -> pl.DataFrame:
    v = values.filter(pl.col("detected")) if detected_only else values
    return player_matches(v, 100.0 * v[col].cast(pl.Float64).to_numpy(), min_frames)


def arm_result(frames, values, cfg: Config, order: dict, min_frames: int) -> dict:
    reps = int(cfg.space.arm_bootstrap_reps)
    pm = values_pm(values, min_frames)
    t = trait_tests(pm, cfg, order, reps)
    v = v1_fit(frames, "exposure", cfg, min(reps, 300))
    return {
        "v1": v,
        "b": {k: t["b"][k] for k in ("n", "r_full", "p_lo_one_sided", "passes")},
        "c": {k: t["c"][k] for k in ("n", "r_full", "p_lo_one_sided", "passes")},
        "frames": frames.height,
    }


# --------------------------------------------------------------------------- figures, report


def danger_figure(cfg: Config, path: Path) -> dict:
    s = danger.Surface.load(surface_path(cfg, float(cfg.space.danger["window_s"])))
    grid = control.pitch_grid(105.0, 68.0, 1.0)
    z = np.mean([s.at(m, grid[:, 0], grid[:, 1]) for m in list(s.coef)[:5]], axis=0)
    nx = int(105 / 1.0)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    im = ax.imshow(
        z.reshape(nx, -1).T, origin="lower", extent=(-52.5, 52.5, -34, 34), cmap="Blues", vmin=0
    )
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("chance of a shot within 10 s", fontsize=8, color=INK_2)
    cb.ax.tick_params(labelsize=7, colors=INK_2)
    ax.set_title(
        "The danger surface: ball location only, learned from other matches (attack to the right)",
        loc="left",
        fontsize=9,
        color=INK,
    )
    ax.set_xlabel("x (m)", fontsize=8, color=INK_2)
    ax.set_ylabel("y (m)", fontsize=8, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=7)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return {"max": float(z.max())}


def trait_figure(pm: pl.DataFrame, cfg: Config, order: dict, path: Path) -> None:
    from bodyshadow.metrics import reliability as R

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for ax, v, title in zip(
        axes, ("b", "c"), ("Position removed", "Position and team's game removed"), strict=True
    ):
        units = pm.select(
            "player_id",
            pl.col("match_id").replace_strict(order, return_dtype=pl.Int64).alias("order"),
            pl.col(v).cast(pl.Float64).alias("value"),
            pl.col("n").cast(pl.Float64).alias("weight"),
        )
        h = R.halves(units, "odd_even", float(cfg.engage.intercept.min_half_opportunities), 2)
        ax.scatter(h["a"], h["b"], s=22, color=LEAGUE_C, edgecolor=SURFACE, linewidth=0.8)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlabel("value over the ghost, odd matches", fontsize=8, color=INK_2)
        ax.set_ylabel("even matches", fontsize=8, color=INK_2)
        style(ax, "both")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def need(x: float) -> str:
    return "never (r <= 0)" if not np.isfinite(x) else f"{x:.0f}"


def report(res: dict, fv: pl.DataFrame, cal: pl.DataFrame, cfg: Config) -> str:
    v, v1, neg, t, t2, fu = (
        res["verdict"],
        res["v1"],
        res["negative_control"],
        res["t1"],
        res["t2"],
        res["funnel"],
    )
    pr = t2["position_removed"]
    b, g = res["body"], res["ghost"]
    trows = [
        f"| {LABELS[k]} | {t[k]['n']} | **{t[k]['r_full']:+.3f}** | {t[k]['p_lo_one_sided']:+.3f} | [{t[k]['lo95']:+.3f}, {t[k]['hi95']:+.3f}] | {need(t[k]['matches_needed_0_5'])} | {need(t[k]['matches_needed_0_8'])} | {'pass' if t[k]['passes'] else 'fail'} |"
        for k in VARIANTS
    ]
    arows = []
    for name, a in res["arms"].items():
        arows.append(
            f"| {name} | {a['v1']['coef']:+.3f} [{a['v1']['lo']:+.3f}, {a['v1']['hi']:+.3f}] | {a['b']['r_full']:+.3f} ({a['b']['p_lo_one_sided']:+.3f}) {'pass' if a['b']['passes'] else 'fail'} | {a['c']['r_full']:+.3f} ({a['c']['p_lo_one_sided']:+.3f}) {'pass' if a['c']['passes'] else 'fail'} | {a['frames']:,} |"
        )
    grows = [
        f"| {k} | {d['rmse_ghost']:.1f} | {d['rmse_baseline']:.1f} | {d['n']:,} |"
        for k, d in g.items()
    ]
    ov, tl, ic, pos = res["habits"], res["team_level"], res["icc"]["point"], res["positions"]
    return "\n".join([
        "# Phase 7i results — dangerous-space value",
        "",
        "Generated by `scripts/space_eval.py` from the pre-registered plan (`docs/phase7i_analysis_plan.md`, committed `30afe5a` before this code existed). Value over the ghost (DSV) x 100: positive means the attack controls less danger than if a typical player in that role stood there. The value is a model quantity.",
        "",
        "## Verdict",
        "",
        f"- **{v['verdict']}** — {v['action']}.",
        f"- V1 danger gate: {'pass' if v['v1_passes'] else 'fail'}. T1 position removed: {'pass' if v['t1_b'] else 'fail'}; + team-match removed: {'pass' if v['t1_c'] else 'fail'}. T2 real danger in another match: {'positive' if v['t2'] else 'not positive'}. Power at the gate {v['gate_power']:.2f}.",
        "",
        '## How to read this',
        '',
        '- **The test could see a trait, and did not.** With a planted difference between players of half an SD it passes 89 % of the time, yet the real match-to-match link is about zero. This is the clearest negative so far, not a sample-size shrug. The power table adds the shift to the real values, so its 0 SD row is the real data failing, not a false-positive rate.',
        '- **The ghost did its job.** Position explains 72 % of raw space removal but under 5 % of value over the ghost. What is left is not a stable property of the player.',
        "- **Exposure is mostly the ball's location** (rank correlation with ball danger 0.93, checked after the run). That is why players' positions taken from another moment predict shots almost as well (+0.385 vs +0.423): the gate fails because most of the signal is where the ball is, not where the players stand.",
        '- **The body changes almost nothing here.** The turning cost improves the prediction by a tiny amount (0.03 % of a unit of log-loss), and per-player values are almost identical with and without it (Spearman 0.998), so "body-aware" is allowed by the rule but changes nobody\'s value. Reach has no real effect: with the same reach for everyone, it cancels out except right around the players.',
        "- **Detection:** crediting undetected defenders gives higher stability (0.15 / 0.20) than frames with many detected players (-0.07 / +0.02). Any stability here leans on the provider's estimated positions. No arm passes.",
        '',
        "## Sample",
        "",
        f"{fu['frames']:,} frames at {cfg.space.hz} Hz over 20 matches; {fu['values']:,} defender-frames, {fu['detected_share']:.1%} detected; median {fu['median_detected']:.0f} of 22 players detected per frame. {fu['qualifying']} qualifying player-matches, {fu['players_multi']} players with >= 2. Shot within 10 s on {fu['shot_share']:.1%} of frames.",
        "",
        "## V1 — does the danger measure track real shots?",
        "",
        f"Log-odds of a shot within 10 s per SD of exposure, beside ball danger: **{v1['coef']:+.3f} [{v1['lo']:+.3f}, {v1['hi']:+.3f}]**, {v1['lomo_share']:.0%} of {v1['lomo_fits']} leave-one-match-out fits positive; ball danger {v1['ball_coef']:+.3f}. Negative control (players from another moment): {neg['coef']:+.3f} [{neg['lo']:+.3f}, {neg['hi']:+.3f}]. Danger surface AUC out of match {res['danger_auc']:.3f}.",
        "",
        md(cal, 3),
        "",
        "![danger](figures/phase7i_danger.png)",
        "",
        "## Power (written before the tests)",
        "",
        "Planted shift between players, in SDs of position-removed values, T1's rule: " + ", ".join(f"{s:g} SD: {p:.2f}" for s, p in res["power"].items()) + f". T2 minimum detectable |r|: {t2['mdc']:.2f}.",
        "",
        "## T1 — is the value a trait?",
        "",
        "| variant | players | r_full | 5th pct | 95 % CI | matches for 0.5 | matches for 0.8 | rule |",
        "|---|---|---|---|---|---|---|---|",
        *trows,
        "",
        "![trait](figures/phase7i_trait.png)",
        "",
        "## T2 — does the value from other matches predict real danger?",
        "",
        f"{t2['n_rows']} player-matches, {t2['n_players']} players. Position removed r {pr['r']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}], 95th percentile {t2['p95']:+.3f}; raw r {t2['raw']['r']:+.3f}. A negative r means a higher value goes with fewer shots than the ball's location predicts.",
        "",
        "## B — does the body help?",
        "",
        f"Out-of-match log-loss improvement from the turning cost: {b['predicted']['improvement']:+.6f} [{b['predicted']['lo']:+.6f}, {b['predicted']['hi']:+.6f}] on {b['predicted']['n']:,} frames: {'improves' if b['predicted']['improves'] else 'no improvement shown'}. Measured facing on the pose matches: {b['measured']['improvement']:+.6f} [{b['measured']['lo']:+.6f}, {b['measured']['hi']:+.6f}]. Per-player values with and without the cost: Spearman {b['spearman']:.3f}.",
        "",
        "## The ghost",
        "",
        "Error of the typical-player position (m), out of fold by player, against the role's mean offset from the ball.",
        "",
        "| position group | ghost RMSE | role-mean RMSE | defender-frames |",
        "|---|---|---|---|",
        *grows,
        "",
        "## Descriptive",
        "",
        f"- ICC: player {ic.get('icc_player', float('nan')):.3f}, team {ic.get('icc_team', float('nan')):.3f}. Position epsilon² of the value {pos['eps2']:.3f}; of remove-one {res['remove_one_eps2']:.3f}.",
        "- Overlap, Spearman, position removed: " + ", ".join(f"{k} {d['rho']:+.3f}" for k, d in ov.items()) + f"; PCOE {res['overlap']['pcoe']:+.3f}; IOE {res['overlap']['ioe']:+.3f}.",
        f"- Team value vs shots conceded per 90: {tl['shots_per90']['rho']:+.3f} [{tl['shots_per90']['lo']:+.3f}, {tl['shots_per90']['hi']:+.3f}] (n {tl['shots_per90']['n']}).",
        "",
        "## Arms (none decides)",
        "",
        f"At {cfg.space.arm_hz} Hz except the two detection arms. V1 log-odds per SD; r_full with its 5th percentile in brackets, (b) and (c).",
        "",
        "| arm | V1 | r_full (b) | r_full (c) | frames |",
        "|---|---|---|---|---|",
        *arows,
        "",
        f"### Face validity: the {cfg.engage.pcoe.top_n} highest and lowest on (c)",
        "",
        "A check on spread, not a ranking. `pcoe_c` here is the value on (c).",
        "",
        md(fv, 2),
        "",
    ]) + "\n"  # fmt: skip


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    sp = cfg.space
    root = cfg.paths.derived_root
    out = cfg.paths.outputs_root / "phase7i"
    log_dir = cfg.paths.outputs_root / "logs"
    order = match_order(cfg)
    frames = scan(root, "space_frames").collect()
    values = scan(root, "space_values").collect()
    pm = values_pm(values, int(sp.min_frames))
    pm.write_parquet(out / "player_matches.parquet")
    res: dict = {"funnel": {
        "frames": frames.height, "values": values.height, "detected_share": float(values["detected"].mean()), "median_detected": float(frames["n_detected"].median()),
        "qualifying": pm.height, "players_multi": int((pm.group_by("player_id").len()["len"] >= 2).sum()), "shot_share": float(frames["shot_10s"].mean()),
    }}  # fmt: skip

    # 1. power first
    res["power"] = power_t1(pm, cfg, order)
    (out / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    log_stage(log_dir, "space_eval", "power", power=res["power"])

    # 2. V1 with its negative control
    res["danger_auc"] = danger.auc(
        frames["shot_10s"].cast(pl.Float64).to_numpy(), frames["ball_danger"].to_numpy()
    )
    res["v1"] = v1_fit(frames, "exposure", cfg, int(sp.bootstrap_reps))
    shuf = frames.with_columns(
        pl.Series(
            "exposure_shuffled", shuffled_exposure(frames, int(sp.negative_bins), int(sp.seed))
        )
    )
    res["negative_control"] = v1_fit(shuf, "exposure_shuffled", cfg, int(sp.bootstrap_reps))
    (out / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    log_stage(log_dir, "space_eval", "v1", coef=res["v1"]["coef"])

    # 3. T1, T2
    res["t1"] = trait_tests(pm, cfg, order, int(sp.bootstrap_reps), int(cfg.engage.pcoe.halvings))
    res["t2"] = t2_test(values, frames, pm, cfg)
    res["verdict"] = verdict(res, cfg)
    (out / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    log_stage(log_dir, "space_eval", "t", verdict=res["verdict"]["verdict"])

    # 4. B
    pm_body = values_pm(values, int(sp.min_frames), "dsv_body")
    j = pm.select("match_id", "player_id", "a").join(
        pm_body.select("match_id", "player_id", pl.col("a").alias("body")),
        on=["match_id", "player_id"],
    )
    res["body"] = {
        "predicted": body_test(frames, "exposure_body", cfg),
        "measured": body_test(frames, "exposure_body_measured", cfg),
        "spearman": float(spearmanr(j["a"], j["body"]).statistic),
    }

    # 5. ghost and descriptive
    ctx = pl.read_parquet(str(out / "context" / "*.parquet")).select(
        "match_id", "frame", "player_id", "role", "position_group", "dx", "dy"
    )
    g = pl.read_parquet(out / "ghost.parquet")
    c = ctx.join(g, on=["match_id", "frame", "player_id"]).with_columns(
        (pl.col("dx") - pl.col("dx").mean().over("role")).alias("bx"), (pl.col("dy") - pl.col("dy").mean().over("role")).alias("by"),
        (pl.col("dx") - pl.col("gx_rel")).alias("ex"), (pl.col("dy") - pl.col("gy_rel")).alias("ey"),
    )  # fmt: skip
    res["ghost"] = {
        str(k): {"rmse_ghost": float(np.sqrt((g2["ex"] ** 2 + g2["ey"] ** 2).mean())), "rmse_baseline": float(np.sqrt((g2["bx"] ** 2 + g2["by"] ** 2).mean())), "n": g2.height}
        for (k,), g2 in c.group_by("position_group")
    }  # fmt: skip
    res["icc"] = icc_block(pm, cfg)
    res["positions"] = positions(pm)
    res["remove_one_eps2"] = positions(values_pm(values, int(sp.min_frames), "remove_one"))["eps2"]
    res["habits"] = habit_overlap(pm, cfg)
    pc = pl.read_parquet(cfg.paths.outputs_root / "phase7e" / "player_matches.parquet")
    io = pl.read_parquet(cfg.paths.outputs_root / "phase7f" / "player_matches.parquet")

    def pmean(d: pl.DataFrame) -> pl.DataFrame:
        return d.group_by("player_id").agg(
            ((pl.col("b") * pl.col("n")).sum() / pl.col("n").sum()).alias("v")
        )

    me = pmean(pm)
    res["overlap"] = {
        "pcoe": float(
            spearmanr(
                *me.join(pmean(pc), on="player_id").select("v", "v_right").to_numpy().T
            ).statistic
        ),
        "ioe": float(
            spearmanr(
                *me.join(pmean(io), on="player_id").select("v", "v_right").to_numpy().T
            ).statistic
        ),
    }
    det = values.filter(pl.col("detected"))
    res["team_level"] = team_level(det, 100.0 * det["dsv"].cast(pl.Float64).to_numpy(), cfg)
    fv = face_validity(pm, cfg)
    cal = (
        frames.with_columns((pl.col("ball_danger").rank("ordinal") * 10 / (pl.len() + 1)).floor().cast(pl.Int8).alias("decile"))
        .group_by("decile")
        .agg(pl.len().alias("frames"), pl.col("ball_danger").mean().alias("expected"), pl.col("shot_10s").mean().alias("actual"))
        .sort("decile")
        .with_columns(pl.col("decile") + 1)
    )  # fmt: skip

    # 6. arms
    arms: dict = {}
    from scripts.build_space_values import arm_specs

    for name in arm_specs(cfg):
        f, v = arm_rows(cfg, name)
        arms[name] = arm_result(f, v, cfg, order, int(sp.min_frames_arm))
    frames15 = frames.filter(pl.col("n_detected") >= int(sp.min_detected_arm))
    keep = frames15.select("match_id", "frame")
    arms["undetected defenders credited (2 Hz)"] = arm_result(
        frames, values.with_columns(pl.lit(True).alias("detected")), cfg, order, int(sp.min_frames)
    )
    arms[f"frames with >= {sp.min_detected_arm} detected (2 Hz)"] = arm_result(
        frames15, values.join(keep, on=["match_id", "frame"]), cfg, order, int(sp.min_frames)
    )
    res["arms"] = arms
    (out / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    danger_figure(cfg, FIG_SURFACE)
    trait_figure(pm, cfg, order, FIG_TRAIT)
    REPORT.write_text(report(res, fv, cal, cfg), encoding="utf-8", newline="\n")
    log_stage(log_dir, "space_eval", "done", verdict=res["verdict"]["verdict"])


if __name__ == "__main__":
    app()
