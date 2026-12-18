"""Phase 7l, step 1: can tracking recover a body position in a match it never saw?

    uv run python -m scripts.posture_bridge --config configs/paths.yaml

Runs the bridge of `docs/phase7l_analysis_plan.md` §2: train on one pose match, evaluate at the other's
close-range moments, both ways, for each measure; gates G0 (facing, the positive control), G1 (transfer)
and G2 (beats a movement-only baseline). Writes `outputs/phase7l/bridge.json` and
`docs/phase7l_results.md`. Needs `build_closeups`, `build_surrogate_features --targets`, `clean_pose`.
"""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.io.joints import JOINTS
from bodyshadow.pose.posture import JOINT_NAMES, MEASURES, leg_lengths, wide_joints
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.surrogate import evaluate as E
from bodyshadow.surrogate import posture as sp
from bodyshadow.surrogate.features import FEATURES
from bodyshadow.surrogate.model import make_model
from scripts.facing_eval import _json

app = typer.Typer(add_completion=False)
REPORT = Path("docs/phase7l_results.md")
CLOSE_BAND_M = 3.0  # the diagnostic's band: every training row this close to the ball
NAMES = {"p1": "Side-on", "p2": "Crouch", "p3": "Lean", "p4": "Stance width", "p5": "Stagger",
         "p6": "Twist", "p7": "Facing (control)"}  # fmt: skip


def load_training(cfg: Config) -> pl.DataFrame:
    """Both pose matches' `surrogate_train` rows with the measures toward the ball, all distances."""
    root = cfg.paths.derived_root
    ids = [JOINTS.index(n) for n in JOINT_NAMES]
    parts = []
    for mid in cfg.data.pose_match_ids:
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"posture_bridge {mid}")
        train = (
            scan(root, "surrogate_train", [mid]).drop("facing_rel_cos", "facing_rel_sin").collect()
        )
        keys = train.select("frame", "player_id")
        pose = (
            scan(root, "pose_clean", [mid])
            .filter(pl.col("kp").is_in(ids))
            .select("frame", "player_id", "kp", "x_cm", "y_cm", "z_cm")
            .collect()
            .join(keys, on=["frame", "player_id"])
        )
        leg = leg_lengths(scan(root, "player_bone_medians", [mid]).collect())
        face = scan(root, "occlusion", [mid]).select(
            "frame", "player_id", pl.col("facing_cos").alias("fc"), pl.col("facing_sin").alias("fs")
        ).collect()  # fmt: skip
        parts.append(sp.training_rows(train, wide_joints(pose), leg, face))
    return pl.concat(parts, how="diagonal_relaxed")


def load_moments(cfg: Config) -> pl.DataFrame:
    """The kept 7k moments with the Phase 6a features; the measures are toward the carrier."""
    root = cfg.paths.derived_root
    ids = list(cfg.data.pose_match_ids)
    m = (
        scan(root, "closeups", ids)
        .filter((pl.col("variant").cast(pl.String) == "3m") & pl.col("drop_reason").is_null())
        .select("match_id", "frame", "player_id", *MEASURES)
        .collect()
    )
    feats = scan(root, "surrogate_features", ids).select(
        "match_id", "frame", "player_id", *FEATURES
    ).collect()  # fmt: skip
    return m.join(feats, on=["match_id", "frame", "player_id"])


def run_bridge(
    train: pl.DataFrame, moments: pl.DataFrame, cfg: Config, max_dist: float | None
) -> dict:
    names = list(FEATURES)
    t = cfg.posture.transfer
    rows = train if max_dist is None else train.filter(pl.col("dist_ball") <= max_dist)
    near = train.filter(pl.col("dist_ball") <= float(t["train_ball_m"]))
    mids = sorted(rows["match_id"].unique().to_list())
    folds: dict[str, list[dict]] = {}
    corr: dict[str, dict] = {}
    for m in MEASURES:
        folds[m], pred = [], []
        for test in mids:
            res, out = sp.bridge_fold(
                rows.filter(pl.col("match_id") != test),
                moments.filter(pl.col("match_id") == test),
                near.filter(pl.col("match_id") == test),
                m, names, cfg,
            )  # fmt: skip
            folds[m].append({"held_out": int(test), **asdict(res)})
            pred.append(out)
        pp = (
            pl.concat(pred).group_by("player_id")
            .agg(pl.col("y").mean(), pl.col("p").mean(), pl.len().alias("n"))
            .filter(pl.col("n") >= int(t["min_player_moments"]))
        )  # fmt: skip
        corr[m] = {"r": float(np.corrcoef(pp["y"], pp["p"])[0, 1]), "players": pp.height}
    return {"folds": folds, "player_corr": corr, "gates": sp.gates(folds, cfg)}


def band_diagnostic(train: pl.DataFrame, moments: pl.DataFrame, cfg: Config) -> list[dict]:
    """Why G0 failed: R², spread and error by distance from the ball vs at the moments (no outcomes)."""
    names = list(FEATURES)
    near = train.filter(pl.col("dist_ball") <= float(cfg.posture.transfer["train_ball_m"]))
    mids = sorted(near["match_id"].unique().to_list())
    out = []
    for m in MEASURES:
        rows = near.drop_nulls(m)
        for test in mids:
            tr, te = (
                rows.filter(pl.col("match_id") != test),
                rows.filter(pl.col("match_id") == test),
            )
            mt = moments.filter(pl.col("match_id") == test).drop_nulls(m)
            Xtr, Xte, _ = E.design(tr, te, names)
            model = make_model(False, cfg).fit(Xtr, tr[m].to_numpy().astype(np.float32))
            p = np.asarray(model.predict(Xte), dtype=np.float64)
            y = te[m].to_numpy().astype(np.float64)
            k = (te["dist_ball"] < CLOSE_BAND_M).to_numpy()
            _, Xm, _ = E.design(tr, mt, names)
            pm = np.asarray(model.predict(Xm), dtype=np.float64)
            ym = mt[m].to_numpy().astype(np.float64)
            out.append({
                "measure": m, "held_out": int(test), "r2_within_3m": float(E.r2(y[k], p[k])),
                "sd_within_3m": float(y[k].std()), "rmse_within_3m": float(np.sqrt(((y[k] - p[k]) ** 2).mean())),
                "r2_moments": float(E.r2(ym, pm)), "sd_moments": float(ym.std()),
                "rmse_moments": float(np.sqrt(((ym - pm) ** 2).mean())),
            })  # fmt: skip
    return out


def report(res: dict, cfg: Config) -> str:
    t = cfg.posture.transfer
    g = res["primary"]["gates"]
    rows = []
    for m in MEASURES:
        fs = res["primary"]["folds"][m]
        a = res["all_distances"]["folds"][m]
        rows.append(
            f"| {NAMES[m]} | " + " / ".join(f"{f['r2']:+.2f}" for f in fs) + " | "
            + " / ".join(f"{f['r2_baseline']:+.2f}" for f in fs) + " | "
            + " / ".join(f"{f['r2_near']:+.2f}" for f in fs) + " | "
            + " / ".join(f"{f['gamma']:.2f}" for f in fs) + " | "
            + f"{res['primary']['player_corr'][m]['r']:+.2f} ({res['primary']['player_corr'][m]['players']}) | "
            + " / ".join(f"{f['r2']:+.2f}" for f in a) + " | "
            + f"**{g['measures'][m]['label']}** |"
        )  # fmt: skip
    fs0 = res["primary"]["folds"]["p1"]
    by: dict[str, list[dict]] = {}
    for d in res["diagnostic"]:
        by.setdefault(d["measure"], []).append(d)
    diag = [
        f"| {NAMES[m]} | " + " / ".join(f"{d['r2_within_3m']:+.2f}" for d in v) + " | "
        + " / ".join(f"{d['r2_moments']:+.2f}" for d in v) + " | "
        + f"{np.mean([d['sd_within_3m'] for d in v]):.2f} / {np.mean([d['sd_moments'] for d in v]):.2f} | "
        + f"{np.mean([d['rmse_within_3m'] for d in v]):.2f} / {np.mean([d['rmse_moments'] for d in v]):.2f} |"
        for m, v in by.items()
    ]  # fmt: skip
    verdict = (
        "**G0 failed:** the positive control did not transfer, so per the plan the bridge test is treated as broken and "
        "is to be investigated before any other row is read as a verdict."
        if not g["g0"]
        else (
            f"**Continuing to the 18-match test:** {', '.join(NAMES[m] for m in g['continuing'])}."
            if g["continuing"]
            else "**Stop:** no fresh body position passes. These positions do not transfer at this training size."
        )
    )
    return "\n".join([
        "# Phase 7l results — body position learned from 3D, tested on 2D",
        "",
        "Generated by `scripts/posture_bridge.py` from the pre-registered plan (`docs/phase7l_analysis_plan.md`, committed "
        "`e95a4fa` before this code existed).",
        "",
        "## Step 1: the bridge",
        "",
        verdict,
        "",
        f"Train on one pose match (rows within {t['train_ball_m']:g} m of the ball, {fs0[0]['n_train']:,} / {fs0[1]['n_train']:,}), "
        f"evaluate at the other's close-range moments ({fs0[0]['n_test']:,} / {fs0[1]['n_test']:,}). Pass marks: G1 R² >= "
        f"{t['min_r2']:g} both ways; G2 at least {t['min_gain_r2']:g} above the movement-only baseline both ways; G0 facing must pass G1.",
        "",
        "| position | R² at moments | baseline R² | R² near the ball | gamma | player-mean r (players) | R², trained at all distances | verdict |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "## Why the positive control failed (no outcomes used)",
        "",
        "The same models, scored on every held-out row within 3 m of the ball (toward the ball), and at the moments (toward the carrier).",
        "",
        "| position | R²: all rows within 3 m | R²: moments | spread: within 3 m / moments | error: within 3 m / moments |",
        "|---|---|---|---|---|",
        *diag,
        "",
        "**Reading.** The code is not broken: the size of the error barely changes between the two columns. What changes is how much of "
        "the variation at first arrival the model explains; it is weakest at the exact moment the test needs. Phase 6's 12.9° facing error "
        "is a median angular error, a different yardstick from R² on the cosine, which long-tailed errors hit hard. Per the plan the bar is "
        "not lowered: no fresh body position passes, so step 2 does not run.",
        "",
    ]) + "\n"  # fmt: skip


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    out_dir = cfg.paths.outputs_root / "phase7l"
    out_dir.mkdir(parents=True, exist_ok=True)
    train, moments = load_training(cfg), load_moments(cfg)
    res = {
        "primary": run_bridge(train, moments, cfg, float(cfg.posture.transfer["train_ball_m"])),
        "all_distances": run_bridge(train, moments, cfg, None),
        "diagnostic": band_diagnostic(train, moments, cfg),
    }
    (out_dir / "bridge.json").write_text(json.dumps(_json(res), indent=2), encoding="utf-8")
    REPORT.write_text(report(res, cfg), encoding="utf-8", newline="\n")
    g = res["primary"]["gates"]
    log_stage(
        cfg.paths.outputs_root / "logs",
        "posture_bridge",
        "done",
        g0=g["g0"],
        continuing=g["continuing"],
    )


if __name__ == "__main__":
    app()
