"""Dangerous-space values for every match (phase 7i).

    uv run python -m scripts.build_space_values --config configs/paths.yaml [--force]
    uv run python -m scripts.build_space_values --config configs/paths.yaml --arms

Primary: the ghost context, the out-of-fold ghost (folds grouped by player), then per match the tables
`space_frames` and `space_values` (`space/control.py`), including the body-aware variant with the
predicted facing, and with the measured facing on the pose matches. `--arms` writes each arm's frames
and values under `outputs/phase7i/arms/<arm>/` at `space.arm_hz`, skipping those already done.
Needs `build_danger_surface`, `surrogate_apply`, `compute_occlusion`.
"""

import time
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io import coords
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import BALL_ID, SpaceFrames, SpaceValues
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.runtime.logging import log_stage
from bodyshadow.runtime.memory import assert_available_ram
from bodyshadow.space import control, danger, ghost
from bodyshadow.surrogate.kinematics import kinematics
from bodyshadow.surrogate.targets import relative_facing
from scripts.build_cover_shadow import all_match_ids
from scripts.build_danger_surface import match_shots, surface_path

app = typer.Typer(add_completion=False)
STAGES = ("space_frames", "space_values")
SECTIONS = ("data", "stream", "surrogate", "space")
CM = 100.0


def out_dir(cfg: Config) -> Path:
    return cfg.paths.outputs_root / "phase7i"


class MatchFrames:
    """One match's selected frames: every player's normalised position and velocity, and the ball."""

    def __init__(self, cfg: Config, mid: int, hz: int):
        pq, root = cfg.paths.parquet_root, cfg.paths.derived_root
        self.cfg, self.mid = cfg, mid
        fps = int(cfg.data.tracking_fps)
        meta = scan(pq, "match_meta", [mid]).collect()
        self.length, self.width = float(meta["pitch_length_m"][0]), float(meta["pitch_width_m"][0])
        dirs = coords.raw_directions_from_table(meta).rename({"team_id": "attacking_team_id"})
        self.roster = (
            scan(pq, "players", [mid])
            .select(
                "player_id",
                "team_id",
                pl.col("is_gk").fill_null(False),
                pl.col("role_name").cast(pl.String).alias("role"),
                pl.col("position_group").cast(pl.String),
            )
            .collect()
        )
        labels = (
            scan(root, "frame_labels", [mid])
            .filter(
                danger.thinned(pl.col("frame"), hz)
                & pl.col("attacking_team_id").is_not_null()
                & pl.col("ball_x_cm").is_not_null()
            )
            .select(
                "frame",
                "sequence_id",
                "possession_id",
                "attacking_team_id",
                (pl.col("ball_x_cm").cast(pl.Float32) / CM).alias("bx"),
                (pl.col("ball_y_cm").cast(pl.Float32) / CM).alias("by"),
            )
            .collect()
        )
        phase = (
            scan(root, "sequences", [mid])
            .select("sequence_id", pl.col("phase_type").cast(pl.String).fill_null("fallback"))
            .collect()
        )
        self.labels = labels.join(phase, on="sequence_id", how="left").with_columns(
            pl.col("phase_type").fill_null("fallback")
        )
        pos = (
            scan(pq, "tracking", [mid])
            .select(
                "period",
                "frame",
                "player_id",
                (pl.col("x_cm").cast(pl.Float32) / CM).alias("x"),
                (pl.col("y_cm").cast(pl.Float32) / CM).alias("y"),
                "is_detected",
            )
            .collect()
        )
        kin = kinematics(pos, fps, cfg.surrogate).select(
            "period", "frame", "player_id", "x", "y", "vx", "vy", "is_detected"
        )
        ball = (
            scan(pq, "ball", [mid])
            .with_columns(pl.lit(BALL_ID, pl.Int32).alias("player_id"))
            .select(
                "period",
                "frame",
                "player_id",
                (pl.col("x_cm").cast(pl.Float32) / CM).alias("x"),
                (pl.col("y_cm").cast(pl.Float32) / CM).alias("y"),
                "is_detected",
            )
            .collect()
        )
        bk = kinematics(ball, fps, cfg.surrogate).select("frame", "vx", "vy", "period")
        keep = self.labels["frame"].implode()
        s = pl.col("raw_dir").cast(pl.Float32)
        tab = self.labels.select("frame", "attacking_team_id")
        self.players = (
            kin.filter(pl.col("frame").is_in(keep) & pl.col("x").is_not_null())
            .join(tab, on="frame").join(dirs, on=["period", "attacking_team_id"]).join(self.roster, on="player_id")
            .with_columns(*[(pl.col(c) * s).alias(c) for c in ("x", "y", "vx", "vy")])
            .select("frame", "player_id", "team_id", "is_gk", "role", "position_group", "attacking_team_id", "x", "y", "vx", "vy", pl.col("is_detected").fill_null(False))
            .sort("frame", "player_id")
        )  # fmt: skip
        bv = (
            bk.filter(pl.col("frame").is_in(keep))
            .join(tab, on="frame")
            .join(dirs, on=["period", "attacking_team_id"])
            .select("frame", (pl.col("vx") * s).alias("bvx"), (pl.col("vy") * s).alias("bvy"))
        )
        self.labels = self.labels.join(bv, on="frame", how="left")
        counts = self.players.group_by("frame").len()
        self.full = counts.filter(pl.col("len") == 22)["frame"]
        self.frames_total = self.labels.height

    def iter_frames(self):
        by = self.players.filter(pl.col("frame").is_in(self.full.implode())).partition_by(
            "frame", as_dict=True, maintain_order=True
        )
        for r in (
            self.labels.filter(pl.col("frame").is_in(self.full.implode()))
            .sort("frame")
            .iter_rows(named=True)
        ):
            yield r, by[(r["frame"],)]


def build_context(cfg: Config, mid: int) -> pl.DataFrame:
    """The ghost's inputs and targets for one match; own position only as the target (`dx, dy`)."""
    mf = MatchFrames(cfg, mid, int(cfg.space.hz))
    rows = []
    for r, f in mf.iter_frames():
        att = f.filter(pl.col("team_id") == r["attacking_team_id"])
        dfd = f.filter((pl.col("team_id") != r["attacking_team_id"]) & ~pl.col("is_gk"))
        if dfd.height < 3:
            continue
        ball = np.array([r["bx"], r["by"]], dtype=np.float64)
        bv = np.array(
            [
                r["bvx"] if r["bvx"] is not None else np.nan,
                r["bvy"] if r["bvy"] is not None else np.nan,
            ],
            dtype=np.float64,
        )
        axy = att.select("x", "y").to_numpy().astype(np.float64)
        dxy = dfd.select("x", "y").to_numpy().astype(np.float64)
        dv = (
            dfd.select(pl.col("vx").fill_nan(None), pl.col("vy").fill_nan(None))
            .to_numpy()
            .astype(np.float64)
        )
        ids, roles, groups = (
            dfd["player_id"].to_list(),
            dfd["role"].to_list(),
            dfd["position_group"].to_list(),
        )
        for i in range(len(ids)):
            m = np.arange(len(ids)) != i
            row = ghost.context_row(ball, bv, axy, dxy[m], dv[m])
            rows.append(
                (
                    r["frame"],
                    ids[i],
                    roles[i],
                    groups[i],
                    r["phase_type"],
                    float(dxy[i, 0] - ball[0]),
                    float(dxy[i, 1] - ball[1]),
                    *row,
                )
            )
    schema = {
        "frame": pl.Int32,
        "player_id": pl.Int32,
        "role": pl.String,
        "position_group": pl.String,
        "phase_type": pl.String,
        "dx": pl.Float32,
        "dy": pl.Float32,
        **dict.fromkeys(ghost.CONTEXT_NUMERIC, pl.Float32),
    }
    return pl.DataFrame(rows, schema=schema, orient="row").with_columns(
        pl.lit(mid, pl.Int32).alias("match_id")
    )


def ensure_ghosts(cfg: Config, ids: list[int], log_dir: Path) -> None:
    ctx_dir = out_dir(cfg) / "context"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    for mid in ids:
        p = ctx_dir / f"match_id={mid}.parquet"
        if not p.exists():
            assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"space context {mid}")
            build_context(cfg, mid).write_parquet(p)
    for by, name in (("player_id", "ghost.parquet"), ("match_id", "ghost_match.parquet")):
        path = out_dir(cfg) / name
        if path.exists():
            continue
        rows = pl.read_parquet(str(ctx_dir / "*.parquet"))
        t0 = time.perf_counter()
        ghost.fit_ghost(rows, cfg, by).write_parquet(path)
        log_stage(
            log_dir,
            "build_space_values",
            "ghost",
            by=by,
            rows=rows.height,
            seconds=round(time.perf_counter() - t0, 1),
        )


def measured_facing(cfg: Config, mid: int) -> pl.DataFrame | None:
    if mid not in cfg.data.pose_match_ids:
        return None
    root = cfg.paths.derived_root
    occ = (
        scan(root, "occlusion", [mid])
        .select("frame", "player_id", "facing_cos", "facing_sin")
        .collect()
    )
    feats = (
        scan(root, "surrogate_features", [mid])
        .select("frame", "player_id", "x_m", "y_m", "ball_x_m", "ball_y_m")
        .collect()
    )
    d = occ.join(feats, on=["frame", "player_id"])
    return d.select("frame", "player_id").with_columns(
        pl.Series("cos", relative_facing(d)[0]).fill_nan(None)
    )


def compute_match(
    cfg: Config,
    mid: int,
    params: dict,
    hz: int,
    window_s: float,
    ghost_table: pl.DataFrame,
    body: bool,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """`(frames, values)` for one match under `params`; the body columns only when `body`."""
    mf = MatchFrames(cfg, mid, hz)
    surface = danger.Surface.load(surface_path(cfg, window_s))
    grid = control.pitch_grid(mf.length, mf.width, float(params["grid_m"]))
    D = surface.at(mid, grid[:, 0], grid[:, 1]).astype(np.float32)
    window = int(round(window_s * int(cfg.data.tracking_fps)))
    labels = (
        scan(cfg.paths.derived_root, "frame_labels", [mid])
        .filter(danger.thinned(pl.col("frame"), hz))
        .collect()
    )
    targets = danger.shot_targets(labels, match_shots(cfg, mid), window).select(
        "frame", "possession_id", "shot"
    )
    tmap = {int(f): (p, s) for f, p, s in targets.iter_rows()}
    gmap = {
        (int(f), int(p)): (x, y)
        for f, p, x, y in ghost_table.filter(pl.col("match_id") == mid)
        .select("frame", "player_id", "gx_rel", "gy_rel")
        .iter_rows()
    }
    turn = float(params["turn_cost_s"])
    face = meas = {}
    mean_cost = mean_meas = 0.0
    if body:
        pred = (
            scan(cfg.paths.derived_root, "surrogate_pred", [mid])
            .filter(pl.col("usable") & pl.col("facing_cos_hat").is_not_null())
            .select("frame", "player_id", "facing_cos_hat")
            .collect()
        )
        face = {(int(f), int(p)): turn * (1.0 - c) / 2.0 for f, p, c in pred.iter_rows()}
        mean_cost = float(np.mean(list(face.values()))) if face else 0.0
        mf_meas = measured_facing(cfg, mid)
        if mf_meas is not None:
            d = mf_meas.drop_nulls("cos")
            meas = {(int(f), int(p)): turn * (1.0 - c) / 2.0 for f, p, c in d.iter_rows()}
            mean_meas = float(np.mean(list(meas.values()))) if meas else 0.0
    fr_rows, val_rows = [], []
    half_l, half_w = 0.5 * mf.length, 0.5 * mf.width
    for r, f in mf.iter_frames():
        frame = int(r["frame"])
        if frame not in tmap:
            continue
        is_att = (f["team_id"] == r["attacking_team_id"]).to_numpy()
        gk = f["is_gk"].to_numpy()
        xy = f.select("x", "y").to_numpy().astype(np.float32)
        v = f.select("vx", "vy").to_numpy().astype(np.float32)
        ids = f["player_id"].to_numpy()
        det = f["is_detected"].to_numpy()
        ball = np.array([r["bx"], r["by"]], dtype=np.float32)
        weights = D * control.ball_weight(grid, ball, params["ball_reach_m"])
        w = control.influence(xy, v, grid, params)
        a = w[is_att].sum(axis=0)
        dmask = ~is_att
        d_sum = w[dmask].sum(axis=0)
        E = control.exposure(a, d_sum, weights)
        out = np.flatnonzero(dmask & ~gk)
        ghosts = np.array(
            [gmap.get((frame, int(ids[i])), (np.nan, np.nan)) for i in out], dtype=np.float32
        )
        ok = np.isfinite(ghosts).all(axis=1)
        if not ok.any():
            continue
        out, ghosts = out[ok], ghosts[ok]
        gxy = np.clip(ball + ghosts, [-half_l, -half_w], [half_l, half_w])
        gw = control.influence(gxy, v[out], grid, params)
        rem = control.remove_one(a, d_sum, w[out], weights)
        rep = control.replace_one(a, d_sum, w[out], gw, weights)
        dsv = rep - E
        Eb, dsvb, Em = E, dsv, None
        if body:
            cost = np.array(
                [face.get((frame, int(ids[i])), mean_cost) for i in np.flatnonzero(dmask)],
                dtype=np.float32,
            )
            wb = control.influence(xy[dmask], v[dmask], grid, params, cost)
            db = wb.sum(axis=0)
            Eb = control.exposure(a, db, weights)
            pos = {int(k): n for n, k in enumerate(np.flatnonzero(dmask))}
            idx = np.array([pos[int(i)] for i in out])
            gwb = control.influence(gxy, v[out], grid, params, cost[idx])
            dsvb = control.replace_one(a, db, wb[idx], gwb, weights) - Eb
            if meas:
                cm = np.array(
                    [meas.get((frame, int(ids[i])), mean_meas) for i in np.flatnonzero(dmask)],
                    dtype=np.float32,
                )
                Em = control.exposure(
                    a, control.influence(xy[dmask], v[dmask], grid, params, cm).sum(axis=0), weights
                )
        poss, shot = tmap[frame]
        bd = float(surface.at(mid, np.array([ball[0]]), np.array([ball[1]]))[0])
        fr_rows.append((frame, poss, float(E), float(Eb), Em, bd, bool(shot), int(det.sum())))
        err = np.hypot(*(xy[out] - gxy).T)
        top = int(np.argmax(rem))
        team = f["team_id"].to_numpy()
        groups = f["position_group"].to_list()
        for n, i in enumerate(out):
            val_rows.append(
                (
                    frame,
                    int(ids[i]),
                    int(team[i]),
                    bool(det[i]),
                    groups[i],
                    float(rem[n] - E),
                    float(dsv[n]),
                    float(dsvb[n]),
                    float(err[n]),
                    n == top,
                )
            )
    frames = pl.DataFrame(
        fr_rows,
        schema={
            "frame": pl.Int32,
            "possession_id": pl.Int32,
            "exposure": pl.Float32,
            "exposure_body": pl.Float32,
            "exposure_body_measured": pl.Float32,
            "ball_danger": pl.Float32,
            "shot_10s": pl.Boolean,
            "n_detected": pl.Int8,
        },
        orient="row",
    ).with_columns(pl.lit(mid, pl.Int32).alias("match_id"))
    values = pl.DataFrame(
        val_rows,
        schema={
            "frame": pl.Int32,
            "player_id": pl.Int32,
            "team_id": pl.Int32,
            "detected": pl.Boolean,
            "position_group": pl.String,
            "remove_one": pl.Float32,
            "dsv": pl.Float32,
            "dsv_body": pl.Float32,
            "ghost_error_m": pl.Float32,
            "responsible": pl.Boolean,
        },
        orient="row",
    ).with_columns(
        pl.lit(mid, pl.Int32).alias("match_id"), pl.col("position_group").cast(pl.Categorical)
    )
    return frames.select(list(SpaceFrames.to_schema().columns)), values.select(
        list(SpaceValues.to_schema().columns)
    )


def base_params(cfg: Config) -> dict:
    s = cfg.space
    return {
        k: s[k]
        for k in (
            "grid_m",
            "tau_s",
            "ball_reach_m",
            "reaction_s",
            "v_max_mps",
            "reach_m",
            "turn_cost_s",
        )
    }


def arm_specs(cfg: Config) -> dict[str, dict]:
    a, d = cfg.space.arms, cfg.space.danger
    out: dict[str, dict] = {"base_1hz": {}}
    for k in ("tau_s", "reach_m", "ball_reach_m"):
        for v in a[k]:
            out[f"{k}={v}"] = {k: v}
    for w in d["window_arms_s"]:
        out[f"window={w:g}s"] = {"window_s": float(w)}
    out["ghost_match_folds"] = {"ghost": "ghost_match.parquet"}
    return out


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    match_id: Annotated[list[int] | None, typer.Option("--match-id", help="Repeatable.")] = None,
    arms: Annotated[bool, typer.Option(help="Run the arms instead of the primary tables.")] = False,
    force: Annotated[bool, typer.Option(help="Discard existing outputs first.")] = False,
) -> None:
    cfg = load_config(config)
    root, log_dir = cfg.paths.derived_root, cfg.paths.outputs_root / "logs"
    ids = list(match_id) if match_id else all_match_ids(cfg)
    ensure_ghosts(cfg, all_match_ids(cfg), log_dir)
    window = float(cfg.space.danger["window_s"])
    if arms:
        for name, spec in arm_specs(cfg).items():
            params = base_params(cfg) | {
                k: v for k, v in spec.items() if k not in ("window_s", "ghost")
            }
            table = pl.read_parquet(out_dir(cfg) / spec.get("ghost", "ghost.parquet"))
            d = out_dir(cfg) / "arms" / name
            d.mkdir(parents=True, exist_ok=True)
            for mid in ids:
                pf, pv = d / f"frames_{mid}.parquet", d / f"values_{mid}.parquet"
                if pf.exists() and pv.exists():
                    continue
                assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"space arm {name} {mid}")
                fr, va = compute_match(
                    cfg,
                    mid,
                    params,
                    int(cfg.space.arm_hz),
                    float(spec.get("window_s", window)),
                    table,
                    False,
                )
                fr.write_parquet(pf)
                va.write_parquet(pv)
            log_stage(log_dir, "build_space_values", "arm", arm=name)
        return
    for s in STAGES:
        ck.begin_stage(root, s, cfg, force=force, sections=SECTIONS)
    table = pl.read_parquet(out_dir(cfg) / "ghost.parquet")
    total = 0
    for mid in ids:
        if all(ck.chunk_done(ck.match_path(root, s, mid)) for s in STAGES):
            continue
        assert_available_ram(float(cfg.runtime.min_free_ram_gb), f"space values {mid}")
        t0 = time.perf_counter()
        fr, va = compute_match(cfg, mid, base_params(cfg), int(cfg.space.hz), window, table, True)
        ck.write_chunk(fr, ck.match_path(root, STAGES[0], mid), SpaceFrames)
        ck.write_chunk(va, ck.match_path(root, STAGES[1], mid), SpaceValues)
        total += fr.height
        log_stage(
            log_dir,
            "build_space_values",
            "match",
            match_id=mid,
            frames=fr.height,
            values=va.height,
            seconds=round(time.perf_counter() - t0, 1),
        )
    if not match_id:
        for s in STAGES:
            ck.mark_stage_success(root, s, total, cfg, sections=SECTIONS)


if __name__ == "__main__":
    app()
