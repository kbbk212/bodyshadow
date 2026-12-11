"""Phase 7j: what good defending looks like, evaluated as pre-registered.

    uv run python -m scripts.behaviour_eval --config configs/paths.yaml

Runs `docs/phase7j_analysis_plan.md`: the power simulation **first** (written to
`outputs/phase7j/results.json` before any test), then one same-defender model per behaviour (player and
match fixed effects partialled out, possession bootstrap, Holm within each family), the two-halves
replication, the negative-control outcome, the placebo, dose-response, secondary outcomes and arms.
Writes `docs/phase7j_results.md`, `docs/figures/phase7j_behaviours.png` and `outputs/phase7j/`.
Needs `build_behaviours`, `build_press_shadow` (E9).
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

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.shadow import press  # noqa: E402
from bodyshadow.shadow.engage import assert_no_provider_fields  # noqa: E402
from bodyshadow.shadow.payoff import (  # noqa: E402
    cluster_codes,
    cluster_weights,
    rcs_basis,
    rcs_knots,
)
from scripts.facing_eval import _json  # noqa: E402
from scripts.posture_eval import boot_p, holm  # noqa: E402
from scripts.validate import INK, INK_2, LEAGUE_C, MUTED, SURFACE, style  # noqa: E402

app = typer.Typer(add_completion=False)
FIG = Path("docs/figures/phase7j_behaviours.png")
REPORT = Path("docs/phase7j_results.md")

E_NUMERIC = (
    "dist_carrier_m",
    "goal_side",
    "carrier_speed",
    "closing_speed",
    "n_def_between",
    "defender_speed",
)
E_SPLINES = (("carrier_x_m", 4), ("carrier_abs_y_m", 3))
E_CATS = ("phase_type", "subtype")
R_NUMERIC = ("dist_start_m", "defender_speed", "runner_speed")
R_SPLINES = (("runner_x_m", 4), ("runner_abs_y_m", 3))
R_CATS = ("phase_type", "subtype")

# name, column, table, family, binary, predicted sign, covariates dropped, fresh
BEHAVIOURS = {
    "E1": {"label": "Goal side", "col": "e1", "table": "e", "binary": True, "pred": -1, "drop": ("goal_side",), "fresh": True},
    "E2": {"label": "Blocking line", "col": "e2", "table": "e", "binary": False, "pred": -1, "drop": ("goal_side",), "fresh": True},
    "E3": {"label": "Controlled arrival", "col": "e3", "table": "a", "binary": False, "pred": -1, "drop": ("closing_speed",), "fresh": True, "placebo": "placebo_e3"},
    "E4": {"label": "Later press (time to engage)", "col": "e4", "table": "e", "binary": False, "pred": 1, "drop": (), "fresh": True},
    "E5": {"label": "Cover behind", "col": "e5", "table": "e", "binary": True, "pred": -1, "drop": (), "fresh": True},
    "E6": {"label": "Double team", "col": "e6", "table": "e", "binary": True, "pred": -1, "drop": (), "fresh": True},
    "E7": {"label": "Showing outside", "col": "e7", "table": "e", "binary": True, "pred": -1, "drop": (), "fresh": True},
    "E8": {"label": "Facing (replication)", "col": "facing_cos", "table": "e", "binary": False, "pred": -1, "drop": (), "fresh": False, "placebo": "placebo_facing_cos"},
    "E9": {"label": "Forward lane closed (replication)", "col": "e9", "table": "e", "binary": True, "pred": -1, "drop": (), "fresh": False},
    "R1": {"label": "Losing the runner (gap growth)", "col": "r1", "table": "r", "binary": False, "pred": 1, "drop": (), "fresh": True},
    "R2": {"label": "Goal side kept", "col": "r2", "table": "r", "binary": True, "pred": -1, "drop": (), "fresh": True, "extra": ("goal_side_at_f0",)},
    "R3": {"label": "Later reaction to the run", "col": "r3", "table": "r", "binary": False, "pred": 1, "drop": (), "fresh": True},
}  # fmt: skip


def family(name: str) -> str:
    return name[0]


# --------------------------------------------------------------------------- estimation


def nuisance(rows: pl.DataFrame, numeric, splines, cats, player_fe: bool = True) -> np.ndarray:
    cols = [np.ones(rows.height)]
    for c in numeric:
        cols.append(rows[c].cast(pl.Float64).to_numpy())
    for c, df in splines:
        x = rows[c].cast(pl.Float64).to_numpy()
        cols.extend(rcs_basis(x, rcs_knots(x, int(df))).T)
    names = [*cats, "match_id", "player_id" if player_fe else "position_group"]
    for c in names:
        v = rows[c].cast(pl.String).fill_null("none").to_numpy()
        for lev in sorted(set(v))[1:]:
            cols.append((v == lev).astype(np.float64))
    assert_no_provider_fields([*numeric, *cats])
    return np.column_stack(cols)


class Partial:
    """Partials a nuisance design out of any vector; rank-safe, since player effects nest in matches."""

    def __init__(self, Z: np.ndarray):
        z = Z / np.maximum(np.abs(Z).max(axis=0), 1e-12)
        u, s, _ = np.linalg.svd(z, full_matrices=False)
        self.U = u[:, s > s[0] * 1e-10]

    def __call__(self, v: np.ndarray) -> np.ndarray:
        return v - self.U @ (self.U.T @ v)


def boot_coef(
    rx: np.ndarray, ry: np.ndarray, codes: np.ndarray, W: np.ndarray
) -> tuple[float, np.ndarray]:
    k = W.shape[1]
    sxy = np.bincount(codes, weights=rx * ry, minlength=k)
    sxx = np.bincount(codes, weights=rx * rx, minlength=k)
    return float(sxy.sum() / sxx.sum()), (W @ sxy) / (W @ sxx)


def spec_of(table: str, drop=(), extra=(), speed: bool = True) -> tuple:
    numeric = R_NUMERIC if table == "r" else E_NUMERIC
    numeric = tuple(
        c for c in numeric if c not in drop and (speed or c != "defender_speed")
    ) + tuple(extra)
    return numeric, (R_SPLINES if table == "r" else E_SPLINES), (R_CATS if table == "r" else E_CATS)


def fit(rows: pl.DataFrame, col: str, outcome: str, table: str, binary: bool, cfg: Config, drop=(), extra=(),
        reps: int | None = None, player_fe: bool = True, speed: bool = True) -> dict:  # fmt: skip
    b = cfg.behaviour
    numeric, splines, cats = spec_of(table, drop, extra, speed)
    keep = [col, outcome, *numeric, *[s[0] for s in splines]]
    r = rows.drop_nulls(keep)
    x = r[col].cast(pl.Float64).to_numpy()
    sd = float(x.std())
    z = x if binary else x / (sd if sd > 0 else 1.0)
    p = Partial(nuisance(r, numeric, splines, cats, player_fe))
    rx, ry = p(z), p(r[outcome].cast(pl.Float64).to_numpy())
    codes, strata = cluster_codes(r)
    W = cluster_weights(strata, int(reps or b.bootstrap_reps), int(b.seed))
    point, boot = boot_coef(rx, ry, codes, W)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"coef": point, "lo": float(lo), "hi": float(hi), "p": boot_p(boot), "n": r.height, "clusters": int(strata.size),
            "sd": sd, "share": float(x.mean()) if binary else None}  # fmt: skip


def within_player_sd(rows: pl.DataFrame, col: str) -> float:
    v = rows.drop_nulls(col).with_columns(pl.col(col).cast(pl.Float64).alias("_v"))
    return float(
        v.with_columns((pl.col("_v") - pl.col("_v").mean().over("player_id")).alias("_w"))[
            "_w"
        ].std()
    )


def match_halves(rows: dict[int, tuple[int, int]], seed: int) -> dict[int, int]:
    """Each match to a half: shuffled, then to the half that has seen its two teams least."""
    rng = np.random.default_rng(seed)
    order = list(rows)
    rng.shuffle(order)
    seen: list[dict[int, int]] = [{}, {}]
    size = [0, 0]
    out = {}
    for m in order:
        a, b = rows[m]
        c = [seen[h].get(a, 0) + seen[h].get(b, 0) for h in (0, 1)]
        h = 0 if (c[0], size[0]) <= (c[1], size[1]) else 1
        out[m] = h
        size[h] += 1
        seen[h][a] = seen[h].get(a, 0) + 1
        seen[h][b] = seen[h].get(b, 0) + 1
    return out


def dose(
    rows: pl.DataFrame, col: str, outcome: str, table: str, drop, extra, sign: float, cfg: Config
) -> dict:
    numeric, splines, cats = spec_of(table, drop, extra)
    r = rows.drop_nulls([col, outcome, *numeric, *[s[0] for s in splines]])
    ry = Partial(nuisance(r, numeric, splines, cats))(r[outcome].cast(pl.Float64).to_numpy())
    q = (r[col].rank("ordinal") * 5 / (r.height + 1)).floor().cast(pl.Int8).to_numpy()
    means = [float(ry[q == i].mean()) for i in range(5)]
    steps = sum(np.sign(b - a) == np.sign(sign) for a, b in zip(means[:-1], means[1:], strict=True))
    return {
        "quintile_means": means,
        "steps": int(steps),
        "monotone": bool(steps >= int(cfg.behaviour.quintile_min_steps)),
    }


def power(rows: pl.DataFrame, spec: dict, outcome: str, effects, k: int, cfg: Config) -> dict:
    pw, b = cfg.behaviour.power, cfg.behaviour
    numeric, splines, cats = spec_of(spec["table"], spec["drop"], spec.get("extra", ()))
    col = spec["col"]
    r = rows.drop_nulls([col, outcome, *numeric, *[s[0] for s in splines]])
    x = r[col].cast(pl.Float64).to_numpy()
    z = x if spec["binary"] else x / (x.std() or 1.0)
    p = Partial(nuisance(r, numeric, splines, cats))
    rx, ry = p(z), p(r[outcome].cast(pl.Float64).to_numpy())
    codes, strata = cluster_codes(r)
    W = cluster_weights(strata, int(pw["bootstrap_reps"]), int(b.seed))
    rng = np.random.default_rng(int(b.seed) + 1)
    alpha = float(b.holm_alpha) / max(k, 1)
    scale = 0.01 if spec["table"] == "r" else 1.0
    out = {}
    for e in effects:
        hits = 0
        for _ in range(int(pw["reps"])):
            s = rng.choice([-1.0, 1.0], size=strata.size)[codes]
            _, reps = boot_coef(rx, ry * s - float(e) * scale * rx, codes, W)
            hits += boot_p(reps) < alpha
        out[float(e)] = hits / int(pw["reps"])
    return out


def label(name: str, q: dict, padj: float | None, pw: dict, cfg: Config) -> dict:
    """The verdict for one behaviour, plan §5."""
    spec = BEHAVIOURS[name]
    b = cfg.behaviour
    coef = q["primary"]["coef"]
    right = np.sign(coef) == spec["pred"]
    same = np.sign(q["halves"][0]) == np.sign(q["halves"][1]) == np.sign(coef)
    if not spec["fresh"]:
        return {
            "label": "replication",
            "supported": False,
            "right_direction": bool(right),
            "same_halves": bool(same),
        }
    sig = padj is not None and padj < float(b.holm_alpha)
    neg_ok = q["negative_control"]["lo"] <= 0 <= q["negative_control"]["hi"]
    plc = q.get("placebo")
    plc_ok = plc is None or plc["lo"] <= 0 <= plc["hi"]
    dose_ok = q["dose"] is None or q["dose"]["monotone"]
    controls = {"negative_control": bool(neg_ok), "placebo": bool(plc_ok), "dose": bool(dose_ok)}
    gate_e = float(b.power["gate_pp"]) if spec["table"] == "r" else float(b.power["gate_m"])
    if sig and right and same and all(controls.values()):
        lab = "supported"
    elif sig and right and same:
        lab = "situation effect"
    elif sig and not right:
        lab = "opposite direction"
    elif pw.get(gate_e, 0.0) < float(b.power["gate"]):
        lab = "underpowered"
    else:
        lab = "not shown"
    return {"label": lab, "supported": lab == "supported", "right_direction": bool(right), "same_halves": bool(same),
            "significant": bool(sig), "controls": controls}  # fmt: skip


def ladder(res: dict) -> dict:
    sup = [n for n, v in res["labels"].items() if v["supported"]]
    if not sup:
        line = "no behaviour clears the controls; report the table, including situation effects"
    elif len(sup) == 1:
        line = "a pooled finding: this behaviour goes with less danger for the same defender; not a player score"
    else:
        line = (
            "a pooled finding; two or more supported, so the process score (stage 2) is to be run"
        )
    return {"supported": sup, "action": line, "stage2": len(sup) >= 2}


# --------------------------------------------------------------------------- data


def load(cfg: Config) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    b, root = cfg.behaviour, cfg.paths.derived_root
    u = (
        scan(root, "behaviour_units")
        .collect()
        .with_columns(
            pl.col("carrier_y_m").abs().alias("carrier_abs_y_m"),
            pl.col("goal_side").alias("e1"),
            (pl.col("cover_dist_m").fill_null(1e9) <= float(b.cover_m)).alias("e5"),
            (pl.col("n_within_5") >= 2).alias("e6"),
        )
    )
    lanes = (
        scan(root, "press_lanes")
        .collect()
        .filter(pl.col("subtype").cast(pl.String).is_in(list(cfg.engage.press.subtypes)))
    )
    shadow = scan(root, "press_shadow").collect()
    flags = press.instant_flags(press.lane_flags(lanes, shadow, float(cfg.shadow.dot_width_m), cfg))
    e9 = flags.filter(pl.col("has_forward_lane")).select(
        "match_id", "event_id", pl.col("fwd_closed_presser").alias("e9")
    )
    u = u.join(e9, on=["match_id", "event_id"], how="left")
    a = (
        scan(root, "arrival_units")
        .collect()
        .with_columns(pl.col("carrier_y_m").abs().alias("carrier_abs_y_m"))
    )
    r = (
        scan(root, "run_units")
        .collect()
        .with_columns(pl.col("runner_y_m").abs().alias("runner_abs_y_m"))
    )
    return u, a, r


def primary(u, a, r, cfg: Config) -> dict[str, pl.DataFrame]:
    e = u.filter(pl.col("subtype").cast(pl.String).is_in(list(cfg.engage.subtypes)))
    runs = r.filter(pl.col("duration_s") >= float(cfg.behaviour.run_window_s))
    return {"e": e, "a": a, "r": runs}


# --------------------------------------------------------------------------- figure and report


def figure(res: dict, path: Path) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.4), dpi=150, gridspec_kw={"width_ratios": [1.5, 1]}
    )
    fig.patch.set_facecolor(SURFACE)
    for ax, fam, xlabel, scale in (
        (axes[0], "E", "carrier progress in 5 s (m; per SD or yes vs no; 95% CI)", 1.0),
        (axes[1], "R", "run targeted (points; per SD or yes vs no; 95% CI)", 100.0),
    ):
        names = [n for n in BEHAVIOURS if family(n) == fam]
        y = np.arange(len(names))
        q = [res["q1"][n]["primary"] for n in names]
        ax.hlines(
            y,
            [v["lo"] * scale for v in q],
            [v["hi"] * scale for v in q],
            color=LEAGUE_C,
            linewidth=2.2,
        )
        ax.plot(
            [v["coef"] * scale for v in q],
            y,
            "o",
            color=LEAGUE_C,
            markersize=7,
            markeredgecolor=SURFACE,
        )
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_yticks(y, [BEHAVIOURS[n]["label"] for n in names])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel, fontsize=8, color=INK_2)
        style(ax, "x")
    axes[0].set_title(
        "At an engagement, each defender vs themselves", loc="left", fontsize=9, color=INK
    )
    axes[1].set_title("Tracking a run", loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fmt(d: dict, scale: float = 1.0, digits: int = 2) -> str:
    return f"{d['coef'] * scale:+.{digits}f} [{d['lo'] * scale:+.{digits}f}, {d['hi'] * scale:+.{digits}f}]"


def report(res: dict, cfg: Config) -> str:
    fu, lad = res["funnel"], res["ladder"]
    fresh = [n for n, s in BEHAVIOURS.items() if s["fresh"]]
    n_fresh = len(fresh)
    n_fail = sum(not res["labels"][n]["controls"]["negative_control"] for n in fresh)
    rows, pw_rows, sec_rows = [], [], []
    for n, spec in BEHAVIOURS.items():
        q, lab = res["q1"][n], res["labels"][n]
        sc = 100.0 if spec["table"] == "r" else 1.0
        plc = fmt(q["placebo"], sc) if q.get("placebo") else "-"
        ds = f"{q['dose']['steps']}/4" if q["dose"] else "-"
        padj = res["holm"].get(n)
        rows.append(
            f"| {n} {spec['label']} | {q['primary']['n']:,} | {fmt(q['primary'], sc)} | {padj if padj is None else round(padj, 3)} | "
            f"{q['halves'][0] * sc:+.2f} / {q['halves'][1] * sc:+.2f} | {fmt(q['negative_control'])} | {plc} | {ds} | {fmt(q['no_player_effects'], sc)} | "
            f"{q['within_player_sd']:.2f} | **{lab['label']}** |"
        )
        pw_rows.append(
            f"| {n} | " + " | ".join(f"{v:.2f}" for v in res["power"][n].values()) + " |"
        )
        sec_rows.append(
            f"| {n} {spec['label']} | "
            + " | ".join(fmt(v, 100.0) for v in q["secondary"].values())
            + " |"
        )
    names = [a for a in res["arms"]]
    arm_rows = []
    for a in names:
        for n, v in res["arms"][a].items():
            sc = 100.0 if BEHAVIOURS[n]["table"] == "r" else 1.0
            arm_rows.append(f"| {a} | {n} | {fmt(v, sc)} | {v['n']:,} |")
    return "\n".join([
        "# Phase 7j results — what good defending looks like",
        "",
        "Generated by `scripts/behaviour_eval.py` from the pre-registered plan (`docs/phase7j_analysis_plan.md`, committed `6d30aef` before this code "
        "existed; clarifications C1–C7 written before this run). Each defender is compared with themselves. Family E: metres of carrier progress in 5 s. "
        "Family R: percentage points of the run being targeted. Per SD for continuous behaviours; yes vs no for binary ones. Associations only.",
        "",
        "## Verdict",
        "",
        f"- **Supported:** {', '.join(lad['supported']) or 'none'}.",
        f"- **Ladder:** {lad['action']}.",
        "",
        "## How to read this",
        "",
        f"- **The negative control fails for {n_fail} of {n_fresh} fresh behaviours.** What a defender is doing at a moment is shaped by what just happened, "
        "so behaviour and situation are tangled in this data. The control is strict, and that is its job: an effect that also shows up before the moment cannot "
        "be credited to the behaviour.",
        "- **Goal side, blocking line and showing outside go with MORE progress,** for the same defender, in both halves. The controls fail for all three, so this is not evidence against coaching. "
        "One untested possibility: a defender behind the ball may be chasing a carrier who is already in trouble.",
        "- **Losing a runner is the nearest miss:** a wider gap goes with the run being targeted more often, in the predicted direction, in both halves and in every "
        "window, but its control fails narrowly, so it is labelled a situation effect.",
        "- **Facing repeats 7c's pattern:** an effect that a far-away teammate shows too.",
        "",
        "## Sample",
        "",
        f"Family E: {fu['e']:,} engagement units, {fu['e_players']} defenders. E3 at arrival: {fu['a']:,} units. Family R: {fu['r']:,} runs of >= "
        f"{cfg.behaviour.run_window_s:g} s, {fu['r_players']} responsible defenders ({fu['run_drops']}).",
        "",
        "## Results",
        "",
        "| behaviour | units | effect [95 % CI] | Holm p | half 1 / half 2 | negative control (m) | placebo | dose | without player effects | within-player SD | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "![behaviours](figures/phase7j_behaviours.png)",
        "",
        "E4, R1 and R3 are coded so a larger value is worse; the prediction for them is a positive effect.",
        "",
        "## Power (written before the tests)",
        "",
        f"Share of {cfg.behaviour.power['reps']} replicates detected, two-sided at 0.05 / k. Family E effects {list(cfg.behaviour.power['effects_m'])} m; family R "
        f"effects {list(cfg.behaviour.power['effects_pp'])} points.",
        "",
        "| behaviour | 0 | low | gate | high |",
        "|---|---|---|---|---|",
        *pw_rows,
        "",
        "## Secondary outcomes (points; none decides)",
        "",
        "E: lost within 3 s, shot within 10 s. R: received, shot within 10 s.",
        "",
        "| behaviour | first | second |",
        "|---|---|---|",
        *sec_rows,
        "",
        "## Arms (none decides)",
        "",
        "| arm | behaviour | effect [95 % CI] | units |",
        "|---|---|---|---|",
        *arm_rows,
        "",
    ]) + "\n"  # fmt: skip


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    b = cfg.behaviour
    out_dir = cfg.paths.outputs_root / "phase7j"
    log_dir = cfg.paths.outputs_root / "logs"
    u, a, r = load(cfg)
    tables = primary(u, a, r, cfg)
    funnel: dict = {}
    drops: dict = {}
    for f in sorted((out_dir / "funnel").glob("match_id=*.json")):
        for k, v in (json.loads(f.read_text(encoding="utf-8")).get("run_drops") or {}).items():
            drops[k] = drops.get(k, 0) + v
    funnel |= {"e": tables["e"].height, "e_players": tables["e"]["player_id"].n_unique(), "a": tables["a"].height,
               "r": tables["r"].height, "r_players": tables["r"]["player_id"].n_unique(), "run_drops": drops}  # fmt: skip
    res: dict = {"funnel": funnel}

    # 1. power first
    pw = b.power
    k_f = {"E": sum(1 for n, s in BEHAVIOURS.items() if family(n) == "E" and s["fresh"]),
           "R": sum(1 for n, s in BEHAVIOURS.items() if family(n) == "R" and s["fresh"])}  # fmt: skip
    res["power"] = {}
    for n, spec in BEHAVIOURS.items():
        out = "targeted" if spec["table"] == "r" else "progress_m"
        eff = pw["effects_pp"] if spec["table"] == "r" else pw["effects_m"]
        res["power"][n] = power(tables[spec["table"]], spec, out, eff, k_f[family(n)], cfg)
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    log_stage(log_dir, "behaviour_eval", "power", done=True)

    # 2. stage 1
    meta = (
        scan(cfg.paths.parquet_root, "match_meta")
        .select("match_id", "home_team_id", "away_team_id")
        .collect()
    )
    halves = match_halves(
        {int(m): (int(h), int(aw)) for m, h, aw in meta.iter_rows()}, int(b.halves_seed)
    )
    res["halves"] = {str(k): v for k, v in halves.items()}
    res["q1"] = {}
    for n, spec in BEHAVIOURS.items():
        t, tab, col = spec["table"], tables[spec["table"]], spec["col"]
        out = "targeted" if t == "r" else "progress_m"
        kw = {
            "table": t,
            "binary": spec["binary"],
            "cfg": cfg,
            "drop": spec["drop"],
            "extra": spec.get("extra", ()),
        }
        q: dict = {"primary": fit(tab, col, out, **kw)}
        half = pl.col("match_id").replace_strict(halves, return_dtype=pl.Int8)
        hrows = tab.with_columns(half.alias("_h"))
        q["halves"] = [
            fit(hrows.filter(pl.col("_h") == h), col, out, reps=50, **kw)["coef"] for h in (0, 1)
        ]
        q["negative_control"] = fit(tab, col, "progress_before_m", **kw)
        q["dose"] = (
            None
            if spec["binary"]
            else dose(
                tab, col, out, t, spec["drop"], spec.get("extra", ()), q["primary"]["coef"], cfg
            )
        )
        if spec.get("placebo"):
            q["placebo"] = fit(
                tab,
                spec["placebo"],
                out,
                table=t,
                binary=False,
                cfg=cfg,
                drop=spec["drop"],
                extra=("placebo_dist_m",),
            )
        q["no_player_effects"] = fit(
            tab, col, out, player_fe=False, reps=int(b.arm_bootstrap_reps), **kw
        )
        q["within_player_sd"] = within_player_sd(tab, col)
        sec = ("received", "shot_10s") if t == "r" else ("lost_3s", "shot_10s")
        q["secondary"] = {s: fit(tab, col, s, reps=int(b.arm_bootstrap_reps), **kw) for s in sec}
        res["q1"][n] = q
    res["holm"] = {}
    for fam in ("E", "R"):
        res["holm"] |= holm(
            {
                n: res["q1"][n]["primary"]["p"]
                for n, s in BEHAVIOURS.items()
                if family(n) == fam and s["fresh"]
            }
        )
    res["labels"] = {
        n: label(n, res["q1"][n], res["holm"].get(n), res["power"][n], cfg) for n in BEHAVIOURS
    }
    res["ladder"] = ladder(res)
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    log_stage(log_dir, "behaviour_eval", "stage1", supported=res["ladder"]["supported"])

    # 3. arms
    ar = int(b.arm_bootstrap_reps)
    arms: dict[str, dict] = {
        "3 s horizon": {},
        "8 s horizon": {},
        "subtype other included": {},
        "detected carrier only": {},
        "without defender speed": {},
    }
    other = u
    for n, spec in BEHAVIOURS.items():
        t, tab, col = spec["table"], tables[spec["table"]], spec["col"]
        out = "targeted" if t == "r" else "progress_m"
        kw = {
            "table": t,
            "binary": spec["binary"],
            "cfg": cfg,
            "drop": spec["drop"],
            "extra": spec.get("extra", ()),
            "reps": ar,
        }
        arms["without defender speed"][n] = fit(tab, col, out, speed=False, **kw)
        if t == "e":
            arms["3 s horizon"][n] = fit(tab, col, "progress_3s_m", **kw)
            arms["8 s horizon"][n] = fit(tab, col, "progress_8s_m", **kw)
            arms["subtype other included"][n] = fit(other, col, out, **kw)
            arms["detected carrier only"][n] = fit(
                tab.filter(pl.col("carrier_detected").fill_null(False)), col, out, **kw
            )
    e_kw = {"table": "e", "binary": True, "cfg": cfg, "reps": ar}
    for w in b.cover_arms_m:
        d = tables["e"].with_columns(
            (pl.col("cover_dist_m").fill_null(1e9) <= float(w)).alias("_x")
        )
        arms.setdefault(f"E5 within {w:g} m", {})["E5"] = fit(d, "_x", "progress_m", **e_kw)
    for w, c in zip(b.double_team_arms_m, ("n_within_3", "n_within_8"), strict=True):
        d = tables["e"].with_columns((pl.col(c) >= 2).alias("_x"))
        arms.setdefault(f"E6 within {w:g} m", {})["E6"] = fit(d, "_x", "progress_m", **e_kw)
    for w, tag in zip(b.run_window_arms_s, ("_short", "_long"), strict=True):
        d = r.filter(pl.col("duration_s") >= float(w))
        for n in ("R1", "R2", "R3"):
            spec = BEHAVIOURS[n]
            arms.setdefault(f"run window {w:g} s", {})[n] = fit(
                d,
                f"{spec['col']}{tag}",
                "targeted",
                "r",
                spec["binary"],
                cfg,
                extra=spec.get("extra", ()),
                reps=ar,
            )
    res["arms"] = arms
    (out_dir / "results.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    figure(res, FIG)
    REPORT.write_text(report(res, cfg), encoding="utf-8", newline="\n")
    log_stage(log_dir, "behaviour_eval", "done", supported=res["ladder"]["supported"])


if __name__ == "__main__":
    app()
