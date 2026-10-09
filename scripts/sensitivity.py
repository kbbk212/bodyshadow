"""Phase 5b sensitivity: how much the xGPpos ranking moves under its assumptions.

    uv run python -m scripts.sensitivity --config configs/paths.yaml [--skip-recompute]

1. **Fast axes** (aim prior, location term, keeper) are replayed from the hits store: one-at-a-time
   low/high runs and `value.sensitivity.lhs_draws` Latin-hypercube draws over all of them jointly.
   The replay at the defaults must reproduce `delta_v` — checked before anything else.
2. **Recompute axes** (radii, torso, ball height, ground anchoring, joint jitter, canonical facing)
   re-run `scripts.compute_xgppos` under a config override into their own stage (`dv_<axis>_<v>`),
   checkpointed and resumable; joint jitter runs 5 seeded draws.
3. Every run is compared with the default ranking: Spearman rho, top-n overlap, median rank change.

Writes `outputs/phase5/{sensitivity.parquet, sensitivity_ranks.parquet, sensitivity.json}` and
`docs/figures/phase5_tornado.png`. Needs `scripts.aggregate_xgppos`.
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
import yaml  # noqa: E402

from bodyshadow.config import Config, load_config  # noqa: E402
from bodyshadow.geometry.frames import GoalFrame  # noqa: E402
from bodyshadow.geometry.goal import goal_grid  # noqa: E402
from bodyshadow.io.convert import scan  # noqa: E402
from bodyshadow.metrics.aggregate import rank  # noqa: E402
from bodyshadow.runtime import checkpoint as ck  # noqa: E402
from bodyshadow.runtime.logging import log_stage  # noqa: E402
from bodyshadow.value.hits_store import iter_chunks  # noqa: E402
from bodyshadow.value.sensitivity import (  # noqa: E402
    FAST_AXES,
    RECOMPUTE_AXES,
    HitsReplay,
    Params,
    axis_range,
    lhs_draws,
    ranking_from_sums,
    ranking_stability,
)
from scripts.aggregate_xgppos import aggregate  # noqa: E402
from scripts.compute_xgppos import SECTIONS, run_match  # noqa: E402

app = typer.Typer(add_completion=False)
STAGE = "delta_v"
JITTER_DRAWS = 5  # phase05b step 14: five seeded draws of the provider's own joint error
FIG = Path("docs/figures/phase5_tornado.png")
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
LOW, HIGH = "#2a78d6", "#eb6834"  # categorical slots 1-2: the low and the high setting


def default_of(cfg: Config, axis: str):
    """The config's current value of a sweep axis."""
    if axis in FAST_AXES:
        return Params.from_cfg(cfg).__getattribute__(FAST_AXES[axis][0])[FAST_AXES[axis][1]]
    node = cfg
    for part in RECOMPUTE_AXES[axis].split("."):
        node = getattr(node, part)
    return node


def arm_cfg(cfg: Config, stage: str, overrides: dict) -> Config:
    """A Config for one recompute arm: the same roots, plus `overrides`."""
    d = Path(cfg.paths.outputs_root) / "phase5" / "arms" / "configs"
    d.mkdir(parents=True, exist_ok=True)
    entry = {k: Path(v).as_posix() if isinstance(v, Path) else v for k, v in cfg.paths.items()}
    entry["config_dir"] = Path(cfg.paths.config_dir).as_posix()
    base_over = dict(entry.pop("overrides", None) or {})
    entry["overrides"] = {**base_over, **overrides}
    path = d / f"{stage}.yaml"
    path.write_text(yaml.safe_dump(entry, sort_keys=True), encoding="utf-8")
    return load_config(path)


def run_arm(cfg: Config, stage: str, overrides: dict, log_dir: Path) -> pl.DataFrame:
    acfg = arm_cfg(cfg, stage, overrides)
    root = acfg.paths.derived_root
    if not ck.stage_complete(root, stage, acfg, SECTIONS):
        try:  # resume a partial arm; recompute one left by an older config
            ck.begin_stage(root, stage, acfg, sections=SECTIONS)
        except ck.StaleStageError:
            ck.begin_stage(root, stage, acfg, force=True, sections=SECTIONS)
        for mid in [int(m) for m in acfg.data.pose_match_ids]:
            log_stage(log_dir, "sensitivity_arm", "done", **run_match(acfg, mid, stage))
        total = scan(root, stage).select(pl.len()).collect().item()
        ck.mark_stage_success(root, stage, total, acfg, sections=SECTIONS)
    return aggregate(acfg, stage)


def recompute_runs(cfg: Config) -> list[tuple[str, str, dict]]:
    """`(axis, setting, overrides)` for every non-default value of every recompute axis."""
    runs = []
    for axis, key in RECOMPUTE_AXES.items():
        default = default_of(cfg, axis)
        for v in cfg.value.sensitivity[axis]:
            if v == default:
                continue
            if axis == "joint_jitter":
                for draw in range(JITTER_DRAWS):
                    runs.append((axis, f"{v}#{draw}", {key: v, "value.jitter_draw": draw}))
            else:
                runs.append((axis, str(v), {key: v}))
    return runs


def stage_name(axis: str, setting: str) -> str:
    clean = "".join(ch if ch.isalnum() else "_" for ch in setting.lower())
    return f"dv_{axis}_{clean}"


def tornado(cfg: Config, results: pl.DataFrame, bands: pl.DataFrame, summary: dict) -> None:
    oat = results.filter(pl.col("kind") != "lhs")
    rows = []
    for axis in oat["axis"].unique(maintain_order=True):
        sub = oat.filter(pl.col("axis") == axis)
        lo = sub.filter(pl.col("side") == "low")["one_minus_rho"]
        hi = sub.filter(pl.col("side") == "high")["one_minus_rho"]
        rows.append(
            (
                axis,
                float(lo.median()) if lo.len() else 0.0,
                float(hi.median()) if hi.len() else 0.0,
                (float(hi.min()), float(hi.max())) if hi.len() > 1 else None,
                sub.filter(pl.col("side") == "low")["setting"].first(),
                sub.filter(pl.col("side") == "high")["setting"].first(),
            )
        )
    rows.sort(key=lambda r: r[1] + r[2])

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1.35, 1]}, facecolor=SURFACE
    )
    for i, (_axis, lo, hi, spread, s_lo, s_hi) in enumerate(rows):
        if s_lo is not None:
            ax.barh(i, -lo, color=LOW, height=0.6)
            ax.text(-lo - 0.004, i, str(s_lo), ha="right", va="center", fontsize=7, color=INK_2)
        if s_hi is not None:
            ax.barh(i, hi, color=HIGH, height=0.6)
            label = str(s_hi).split("#")[0] + (" (5 draws)" if spread else "")
            x_text = (spread[1] if spread else hi) + 0.004
            ax.text(x_text, i, label, ha="left", va="center", fontsize=7, color=INK_2)
            if spread:
                ax.plot(spread, [i, i], color=INK, linewidth=1.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8, color=INK_2)
    ax.axvline(0, color=INK, linewidth=1)
    lim = max(0.05, max(max(r[1], r[2]) for r in rows) * 1.35)
    ax.set_xlim(-lim, lim)
    ticks = ax.get_xticks()
    ax.set_xticks(ticks, [f"{abs(t):.2f}" for t in ticks], fontsize=8, color=MUTED)
    ax.set_xlabel("1 - Spearman rho vs the default ranking  (low setting left, high right)",
                  fontsize=9, color=INK_2)  # fmt: skip
    ax.set_title("Which assumption moves the ranking most", loc="left", fontsize=11,
                 fontweight="bold", color=INK)  # fmt: skip
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    top = bands.sort("default_rank")
    y = np.arange(top.height)
    bx.hlines(y, top["min_rank"], top["max_rank"], color=LOW, linewidth=6, alpha=0.35)
    bx.plot(top["default_rank"], y, "o", color=INK, markersize=6)
    bx.set_yticks(y, [f"{p}" for p in top["label"]], fontsize=8, color=INK_2)
    bx.invert_yaxis()
    bx.set_xlabel(f"rank across {summary['lhs_draws']} joint draws (dot = default)", fontsize=9,
                  color=INK_2)  # fmt: skip
    bx.set_title(f"Default top {top.height}: rank band", loc="left", fontsize=11,
                 fontweight="bold", color=INK)  # fmt: skip
    bx.set_xlim(0.5, summary["n_ranked"] + 0.5)
    bx.grid(axis="x", color=GRID)
    bx.set_axisbelow(True)
    bx.tick_params(axis="x", colors=MUTED, labelsize=8)
    for spine in ("top", "right", "left"):
        bx.spines[spine].set_visible(False)
    jit = results.filter(pl.col("axis") == "joint_jitter")["rho"]
    fig.suptitle(
        f"xGPpos ranking ({summary['n_ranked']} ranked defenders): steady under the value "
        f"assumptions (50 joint draws, p5 rho {summary['lhs_rho_p5']:.2f}),\n"
        f"not under the body "
        f"measurement (provider pose error: rho {jit.min():.2f}-{jit.max():.2f})",
        x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK,
    )  # fmt: skip
    bx.text(0.0, -0.13, "joint draws vary the aim prior, location term and keeper only",
            transform=bx.transAxes, fontsize=8, color=INK_2)  # fmt: skip
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=int(cfg.figures.dpi), bbox_inches="tight", facecolor=SURFACE)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    skip_recompute: Annotated[bool, typer.Option(help="Fast axes only.")] = False,
) -> None:
    cfg = load_config(config)
    out = Path(cfg.paths.outputs_root) / "phase5"
    log_dir = Path(cfg.paths.outputs_root) / "logs"
    default = pl.read_parquet(out / "xgppos_per90.parquet")
    dt = 1.0 / float(cfg.stream.subsample_hz)
    top_n = int(cfg.validation.top_n_pose)
    sens = cfg.value.sensitivity
    ids = [int(m) for m in cfg.data.pose_match_ids]
    t0 = time.perf_counter()

    goals = {}
    for mid in ids:
        meta = scan(cfg.paths.parquet_root, "match_meta", [mid]).collect()
        goal = GoalFrame.canonical(cfg, float(meta["pitch_length_m"][0]))
        goals[mid] = (goal, goal_grid(goal, int(cfg.geometry.goal_grid.nx),
                                      int(cfg.geometry.goal_grid.nz)))  # fmt: skip
    replay = HitsReplay(list(iter_chunks(cfg.paths.derived_root, STAGE, ids)), goals)
    p0 = Params.from_cfg(cfg)

    # the replay must reproduce the computed stage at the defaults
    check = ranking_from_sums(replay.sums(p0), default, dt)
    gap = check.join(default.select("match_id", "player_id", pl.col("xgppos_per90").alias("ref")),
                     on=["match_id", "player_id"]).select(
        (pl.col("xgppos_per90") - pl.col("ref")).abs().max()
    ).item()  # fmt: skip
    if gap > 1e-4 * max(1e-9, float(default["xgppos_per90"].abs().max())):
        raise RuntimeError(f"hits-store replay differs from delta_v by {gap:.3g}")

    results, ranks = [], []

    def record(kind: str, axis: str, side: str, setting, table: pl.DataFrame, run: str) -> None:
        stab = ranking_stability(default, table, top_n)
        results.append({"kind": kind, "axis": axis, "side": side, "setting": str(setting),
                        "run": run, **stab, "one_minus_rho": 1.0 - stab["rho"]})  # fmt: skip
        ranked = rank(table.with_columns(pl.col("ranked")))
        ranks.append(ranked.select("match_id", "player_id", "rank").with_columns(
            pl.lit(run).alias("run")))  # fmt: skip

    for axis in FAST_AXES:
        lo, hi = axis_range(sens[axis])
        for side, v in (("low", lo), ("high", hi)):
            table = ranking_from_sums(replay.sums(p0.with_values({axis: v})), default, dt)
            record("oat_fast", axis, side, v, table, f"{axis}={v}")
    ranges = {a: axis_range(sens[a]) for a in FAST_AXES}
    for i, draw in enumerate(lhs_draws(ranges, int(sens.lhs_draws), int(cfg.value.seed))):
        table = ranking_from_sums(replay.sums(p0.with_values(draw)), default, dt)
        record("lhs", "joint", "draw", json.dumps({k: round(v, 3) for k, v in draw.items()}),
               table, f"lhs{i:02d}")  # fmt: skip
    log_stage(log_dir, "sensitivity", "fast", seconds=round(time.perf_counter() - t0, 1))

    if not skip_recompute:
        for axis, setting, overrides in recompute_runs(cfg):
            stage = stage_name(axis, setting)
            table = run_arm(cfg, stage, overrides, log_dir)
            numeric = isinstance(default_of(cfg, axis), (int, float)) and not isinstance(
                default_of(cfg, axis), bool
            )
            side = "low" if numeric and float(setting) < float(default_of(cfg, axis)) else "high"
            record("oat_recompute", axis, side, setting, table, stage)

    res = pl.DataFrame(results)
    rk = pl.concat(ranks)
    res.write_parquet(out / "sensitivity.parquet")
    rk.write_parquet(out / "sensitivity_ranks.parquet")

    lhs = res.filter(pl.col("kind") == "lhs")
    top = default.filter(pl.col("rank") <= top_n).select("match_id", "player_id", "rank")
    lhs_ranks = rk.filter(pl.col("run").str.starts_with("lhs"))
    bands = (
        top.join(lhs_ranks, on=["match_id", "player_id"], suffix="_draw")
        .group_by("match_id", "player_id", "rank")
        .agg(
            pl.col("rank_draw").min().alias("min_rank"),
            pl.col("rank_draw").max().alias("max_rank"),
            (pl.col("rank_draw") <= top_n).mean().alias("share_in_top"),
        )  # fmt: skip
        .rename({"rank": "default_rank"})
        .with_columns(pl.format("{} ({})", pl.col("player_id"), pl.col("match_id")).alias("label"))
    )
    big = float(cfg.value.close_range_dv)
    dv = scan(cfg.paths.derived_root, STAGE, ids).select("match_id", "player_id", "dV").collect()
    calm = ranking_from_sums(
        dv.filter(pl.col("dV").abs() <= big)
        .group_by("match_id", "player_id")
        .agg(pl.col("dV").sum().alias("sum_dV")),
        default,
        dt,
    )
    summary = {
        "close_range_dv": big,
        "close_range_frame_share": float((dv["dV"].abs() > big).mean()),
        "rho_without_close_range": ranking_stability(default, calm, top_n)["rho"],
        "n_ranked": int(default["ranked"].sum()),
        "n_defenders": default.height,
        "top_n": top_n,
        "lhs_draws": lhs.height,
        "lhs_rho_median": float(lhs["rho"].median()),
        "lhs_rho_p5": float(lhs["rho"].quantile(0.05)),
        "lhs_top_overlap_median": float(lhs["top_overlap"].median()),
        "lhs_top_overlap_min": float(lhs["top_overlap"].min()),
        "always_top": bands.filter(pl.col("share_in_top") == 1.0)["label"].to_list(),
        "oat": res.filter(pl.col("kind") != "lhs")
        .group_by("axis", "side")
        .agg(
            pl.col("rho").min(),
            pl.col("rho").median().alias("rho_median"),
            pl.col("top_overlap").min(),
            pl.col("median_rank_change").max(),
            pl.col("setting").first(),
        )  # fmt: skip
        .sort("rho")
        .to_dicts(),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "sensitivity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tornado(cfg, res, bands, summary)
    typer.echo(json.dumps({k: v for k, v in summary.items() if k != "oat"}, indent=2))


if __name__ == "__main__":
    app()
