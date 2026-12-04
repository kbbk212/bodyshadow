"""Phase 9: video clips from real data (needs `make data` and the 7m / 7h stages; `render` extra for ffmpeg).

    uv sync --extra render
    uv run python -m scripts.render_clip --config configs/paths.yaml --kind linebreak --list
    uv run python -m scripts.render_clip --config configs/paths.yaml --kind linebreak
    uv run python -m scripts.render_clip --config configs/paths.yaml --kind headscan

linebreak: a 7m line break that a shot follows, on the 2D pitch from tracking, attack to the right; the
defending back line is outlined and its deepest player marks the line. headscan: the 7h moment with the
most head swings, top-down around the defender from the 3D pose, head direction as an arrow, and the head's
angle off the ball over the window. Without `--match-id/--frame` the first candidate is used.
Writes `<outputs>/clips/<kind>_<match>_<frame>/frame_*.png` and `<outputs>/clips/<kind>_<match>_<frame>.mp4`.
The clip is for the video only; it is not part of the repository.
"""

from pathlib import Path
from typing import Annotated

import matplotlib.transforms
import numpy as np
import polars as pl
import typer
from matplotlib.figure import Figure
from mplsoccer import Pitch

from bodyshadow.config import Config, load_config
from bodyshadow.io import coords
from bodyshadow.io.convert import scan
from bodyshadow.io.schemas import BALL_ID
from bodyshadow.io.stream import keep_on_pitch
from bodyshadow.pose import head
from bodyshadow.viz.clip import FrameSpec, stitch, write_frames
from bodyshadow.viz.style import ACCENT, FAIL, INK, MUTED

app = typer.Typer(add_completion=False)
KINDS = ("linebreak", "headscan")


# ----------------------------------------------------------------------------- line break
def break_candidates(cfg: Config) -> pl.DataFrame:
    """7m breaks the attacking team shot after within `backline.shot_window_s`, first shot only; breaks with a
    build-up of at least `min_shot_after_s` first."""
    fps = int(cfg.data.tracking_fps)
    window = int(round(float(cfg.backline.shot_window_s) * fps))
    brk = scan(cfg.paths.derived_root, "backline_breaks").collect()
    shots = (
        scan(cfg.paths.parquet_root, "events", brk["match_id"].unique().to_list())
        .filter(pl.col("end_type").cast(pl.String) == "shot")
        .select("match_id", pl.col("frame_end").alias("shot_frame"), pl.col("team_id").alias("attacking_team_id"))
        .collect()
    )  # fmt: skip
    return (
        brk.join(shots, on=["match_id", "attacking_team_id"], how="inner")
        .filter(pl.col("shot_frame").is_between(pl.col("frame"), pl.col("frame") + window))
        .group_by("match_id", "frame", "team_id", "attacking_team_id", "possession_id")
        .agg(pl.col("shot_frame").min())
        .with_columns(((pl.col("shot_frame") - pl.col("frame")) / fps).alias("shot_after_s"))
        .sort(
            pl.col("shot_after_s") < float(cfg.figures.clip.linebreak.min_shot_after_s),
            "match_id",
            "frame",
        )
    )


def _tracks(frames: np.ndarray, ids: np.ndarray, x: np.ndarray, y: np.ndarray, times: np.ndarray, fps: int) -> dict:  # fmt: skip
    """Per player, positions linearly interpolated at `times` (s, on the tracking clock); NaN when missing."""
    out = {}
    for p in np.unique(ids):
        m = ids == p
        f, px, py = frames[m] / fps, x[m], y[m]
        o = np.argsort(f)
        f, px, py = f[o], px[o], py[o]
        xs, ys = np.interp(times, f, px), np.interp(times, f, py)
        gap = (times < f[0]) | (times > f[-1])
        xs[gap], ys[gap] = np.nan, np.nan
        out[int(p)] = np.column_stack([xs, ys])
    return out


def linebreak_frames(cfg: Config, row: dict) -> tuple[list[FrameSpec], dict]:
    c, pq = cfg.figures.clip, cfg.paths.parquet_root
    mid, f0, shot = int(row["match_id"]), int(row["frame"]), int(row["shot_frame"])
    fps, out_fps = int(cfg.data.tracking_fps), int(c.fps)
    start = f0 - int(round(float(c.linebreak.pre_s) * fps))
    end = min(shot + int(round(float(c.linebreak.after_shot_s) * fps)), f0 + int(round(float(c.linebreak.max_post_s) * fps)))  # fmt: skip
    meta = scan(pq, "match_meta", [mid]).collect()
    length, width = float(meta["pitch_length_m"][0]), float(meta["pitch_width_m"][0])
    track = (
        scan(pq, "tracking", [mid])
        .filter(pl.col("frame").is_between(start, end) & pl.col("x_cm").is_not_null())
        .select("period", "frame", "player_id", "x_cm", "y_cm")
        .collect()
    )
    period = int(track.filter(pl.col("frame") == f0)["period"][0])
    sign = coords.attack_sign(coords.raw_directions_from_table(meta), period, int(row["attacking_team_id"]))  # fmt: skip
    roster = scan(pq, "players", [mid]).select("player_id", "team_id", pl.col("position_group").cast(pl.String)).collect()  # fmt: skip
    ball = (
        scan(pq, "ball", [mid])
        .filter(pl.col("frame").is_between(start, end) & pl.col("x_cm").is_not_null())
        .select("frame", "x_cm", "y_cm")
        .collect()
    )
    times = np.arange(start / fps, end / fps + 1e-9, 1.0 / out_fps)
    t = track.join(roster, on="player_id", how="left")
    xy = _tracks(t["frame"].to_numpy(), t["player_id"].to_numpy(), sign * t["x_cm"].to_numpy() / 100.0, sign * t["y_cm"].to_numpy() / 100.0, times, fps)  # fmt: skip
    b = _tracks(ball["frame"].to_numpy(), np.full(ball.height, BALL_ID), sign * ball["x_cm"].to_numpy() / 100.0, sign * ball["y_cm"].to_numpy() / 100.0, times, fps)[BALL_ID]  # fmt: skip
    team = dict(zip(roster["player_id"].to_list(), roster["team_id"].to_list(), strict=True))
    group = dict(
        zip(roster["player_id"].to_list(), roster["position_group"].to_list(), strict=True)
    )
    line_groups = set(cfg.backline.line_groups)
    defending = int(row["team_id"])
    att = [p for p in xy if team.get(p) == int(row["attacking_team_id"])]
    dfd = [p for p in xy if team.get(p) == defending and group.get(p) not in line_groups]
    line = [p for p in xy if team.get(p) == defending and group.get(p) in line_groups]
    trail = int(round(float(c.linebreak.trail_s) * out_fps))
    specs = []
    for i, tt in enumerate(times):
        lx = np.array([xy[p][i, 0] for p in line])
        specs.append(
            FrameSpec(
                t=float(tt - f0 / fps),
                data={
                    "att": np.array([xy[p][i] for p in att]).reshape(-1, 2),
                    "def": np.array([xy[p][i] for p in dfd]).reshape(-1, 2),
                    "line": np.array([xy[p][i] for p in line]).reshape(-1, 2),
                    "line_x": float(np.nanmax(lx)) if np.isfinite(lx).any() else np.nan,
                    "ball": b[i],
                    "trail": b[max(0, i - trail) : i + 1],
                    "shot": tt >= shot / fps,
                },
            )
        )
    return specs, {"length": length, "width": width, "shot_after_s": (shot - f0) / fps}


def draw_linebreak(cfg: Config, info: dict):
    c = cfg.figures.clip.linebreak
    L, W = info["length"], info["width"]
    pitch = Pitch(pitch_type="custom", pitch_length=L, pitch_width=W, line_color=FAIL, pitch_color="white", linewidth=1.2)  # fmt: skip
    sx, sy = L / 2, W / 2

    def draw(spec: FrameSpec, fig: Figure) -> None:
        d = spec.data
        ax = fig.add_axes((0.03, 0.10, 0.94, 0.80))
        pitch.draw(ax=ax)
        if np.isfinite(d["line_x"]):
            ax.plot([d["line_x"] + sx] * 2, [0, W], color=MUTED, lw=1.4, ls="--", zorder=2)
        ax.scatter(d["def"][:, 0] + sx, d["def"][:, 1] + sy, s=150, color=FAIL, edgecolor="white", lw=1.2, zorder=3)  # fmt: skip
        ax.scatter(d["line"][:, 0] + sx, d["line"][:, 1] + sy, s=170, color=FAIL, edgecolor=INK, lw=2.0, zorder=3)  # fmt: skip
        ax.scatter(d["att"][:, 0] + sx, d["att"][:, 1] + sy, s=150, color=ACCENT, edgecolor="white", lw=1.2, zorder=4)  # fmt: skip
        tr = d["trail"]
        ax.plot(tr[:, 0] + sx, tr[:, 1] + sy, color=INK, lw=1.5, alpha=0.5, zorder=5)
        ax.scatter([d["ball"][0] + sx], [d["ball"][1] + sy], s=60, color=INK, edgecolor="white", lw=1.0, zorder=6)  # fmt: skip
        state = c.label_shot if d["shot"] else (c.label_break if spec.t >= 0 else c.label_before)
        colour = ACCENT if spec.t >= 0 else MUTED
        fig.text(0.03, 0.95, state, fontsize=20, color=colour, fontweight="bold", va="center")
        fig.text(0.97, 0.95, f"{spec.t:+.1f} s", fontsize=16, color=INK, ha="right", va="center")
        fig.text(0.5, 0.065, c.caption, fontsize=13, color=INK, ha="center", va="center")
        fig.text(0.5, 0.025, c.legend, fontsize=10, color=MUTED, ha="center", va="center")

    return draw


# ----------------------------------------------------------------------------- head scanning
def scan_candidates(cfg: Config) -> pl.DataFrame:
    """7h moments near the play, most scans first; with 7h D2's recount present, only moments whose count is the
    same after the longest rolling median (the count does not depend on pose flips)."""
    d = (
        scan(cfg.paths.derived_root, "head_scans")
        .filter(
            pl.col("dist_ball_m").is_between(
                float(cfg.figures.clip.headscan.min_dist_ball_m),
                float(cfg.figures.clip.headscan.max_dist_ball_m),
            )
        )
        .select("match_id", "frame", "player_id", "team_id", "scans", "dist_ball_m")
        .collect()
    )
    flips = cfg.paths.outputs_root / "phase7h" / "flips_moments.parquet"
    if flips.exists():
        k = max(int(x) for x in cfg.scanning.posthoc.median_frames)
        robust = pl.read_parquet(flips).filter(pl.col(f"scans_med{k}") == pl.col("scans"))
        d = d.join(
            robust.select("match_id", "player_id", "frame"),
            on=["match_id", "player_id", "frame"],
            how="inner",
        )
    return d.sort(["scans", "dist_ball_m"], descending=[True, False])


def headscan_frames(cfg: Config, row: dict) -> tuple[list[FrameSpec], dict]:
    from scripts.build_head_scans import HeadTracks  # its raw 25 fps joint loader, one player only

    c, pq = cfg.figures.clip, cfg.paths.parquet_root
    mid, f0, player = int(row["match_id"]), int(row["frame"]), int(row["player_id"])
    pose_fps, out_fps = int(cfg.data.pose_fps), int(c.fps)
    n = int(round(float(cfg.scanning.window_s) * pose_fps))
    tail = int(round(float(c.headscan.after_s) * pose_fps))
    rf = int(round(f0 * pose_fps / int(cfg.data.tracking_fps)))
    start = rf - n
    tracks = HeadTracks(cfg, mid, [player])
    w = tracks.window(player, start, n + tail)
    yaw = head.yaw_nose(w["nose"], w["lEar"], w["rEar"])
    roster = scan(pq, "players", [mid]).select("player_id", "team_id").collect()
    pos = (
        keep_on_pitch(
            scan(pq, "pose_tracking", [mid]).filter(
                pl.col("pose_frame").is_between(start, rf + tail) & pl.col("x_cm").is_not_null()
            ),
            cfg,
            mid,
        )  # fmt: skip
        .select("pose_frame", "player_id", "x_cm", "y_cm")
        .collect()
        .join(roster, on="player_id", how="left")
    )
    times = (start + np.arange(n + tail)) / pose_fps
    xy = _tracks(pos["pose_frame"].to_numpy(), pos["player_id"].to_numpy(), pos["x_cm"].to_numpy() / 100.0, pos["y_cm"].to_numpy() / 100.0, times, pose_fps)  # fmt: skip
    team = dict(zip(roster["player_id"].to_list(), roster["team_id"].to_list(), strict=True))
    me, ball = xy[player], xy.get(BALL_ID)
    origin = head.ear_midpoint(w["lEar"], w["rEar"])  # as 7h measures it
    off = head.angle_to(yaw, origin, ball) if ball is not None else np.full(times.size, np.nan)
    k = int(c.headscan.display_median_frames)
    if k > 1:  # display only: single-frame front/back flips of the nose yaw read as spikes
        off = pl.Series(off).rolling_median(k, min_samples=1, center=True).to_numpy()
    step = max(1, int(round(pose_fps / out_fps)))
    specs = []
    for i in range(0, times.size, step):
        specs.append(
            FrameSpec(
                t=float((start + i - rf) / pose_fps),
                data={
                    "me": me[i],
                    "yaw": yaw[i],
                    "ball": None if ball is None else ball[i],
                    "mates": np.array(
                        [
                            xy[p][i]
                            for p in xy
                            if p not in (player, BALL_ID) and team.get(p) == row["team_id"]
                        ]
                    ).reshape(-1, 2),  # fmt: skip
                    "opps": np.array(
                        [
                            xy[p][i]
                            for p in xy
                            if p != BALL_ID and team.get(p) not in (None, row["team_id"])
                        ]
                    ).reshape(-1, 2),  # fmt: skip
                    "upto": i,
                },
            )
        )
    t_rel = (start + np.arange(times.size) - rf) / pose_fps
    meta = scan(pq, "match_meta", [mid]).collect()
    size = {"length": float(meta["pitch_length_m"][0]), "width": float(meta["pitch_width_m"][0])}
    return specs, {"off": off, "t_rel": t_rel, "scans": int(row["scans"]), **size}


def draw_headscan(cfg: Config, info: dict):
    c = cfg.figures.clip.headscan
    zoom, arrow = float(c.zoom_m), float(c.arrow_m)
    off_ball = float(cfg.scanning.off_ball_deg)
    L, W = info["length"], info["width"]
    pitch = Pitch(pitch_type="custom", pitch_length=L, pitch_width=W, line_color=FAIL, pitch_color="white", linewidth=1.2)  # fmt: skip

    def draw(spec: FrameSpec, fig: Figure) -> None:
        d = spec.data
        ax = fig.add_axes((0.04, 0.10, 0.50, 0.80))
        pitch.draw(ax=ax)
        ax.set_xticks([])
        ax.set_yticks([])
        tr = matplotlib.transforms.Affine2D().translate(L / 2, W / 2) + ax.transData
        ax.set_xlim(d["me"][0] + L / 2 - zoom, d["me"][0] + L / 2 + zoom)
        ax.set_ylim(d["me"][1] + W / 2 - zoom, d["me"][1] + W / 2 + zoom)
        ax.set_aspect("equal")
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(FAIL)
        cx, cy = d["me"]
        ax.scatter(d["mates"][:, 0], d["mates"][:, 1], s=120, color=FAIL, edgecolor="white", zorder=3, transform=tr)  # fmt: skip
        ax.scatter(d["opps"][:, 0], d["opps"][:, 1], s=120, color=ACCENT, edgecolor="white", zorder=3, transform=tr)  # fmt: skip
        if d["ball"] is not None:
            ax.scatter([d["ball"][0]], [d["ball"][1]], s=50, color=INK, zorder=5, transform=tr)
        ax.scatter([cx], [cy], s=260, color=FAIL, edgecolor=INK, lw=2.2, zorder=4, transform=tr)
        if np.isfinite(d["yaw"]):
            a = np.deg2rad(d["yaw"])
            ax.annotate("", (cx + L / 2 + arrow * np.cos(a), cy + W / 2 + arrow * np.sin(a)), (cx + L / 2, cy + W / 2),
                        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 2.5}, zorder=6)  # fmt: skip
        bx = fig.add_axes((0.62, 0.22, 0.34, 0.56))
        t, off, i = info["t_rel"], info["off"], d["upto"]
        bx.axhspan(off_ball, 180, color="#eef1ef", zorder=0)
        bx.text(
            t[-1], off_ball + 2, c.off_ball_label, fontsize=9, color=MUTED, ha="right", va="bottom"
        )
        bx.plot(t[: i + 1], off[: i + 1], color=INK, lw=2)
        bx.axvline(0, color=MUTED, ls=":", lw=1)
        bx.set_xlim(t[0], t[-1])
        bx.set_ylim(0, 180)
        bx.set_xlabel(c.x_label, color=INK, fontsize=10)
        bx.set_ylabel(c.y_label, color=INK, fontsize=10)
        for s in ("top", "right"):
            bx.spines[s].set_visible(False)
        fig.text(0.04, 0.95, c.title.format(scans=info["scans"]), fontsize=18, color=INK, fontweight="bold", va="center")  # fmt: skip
        fig.text(0.96, 0.95, f"{spec.t:+.1f} s", fontsize=16, color=INK, ha="right", va="center")
        fig.text(0.04, 0.05, c.caption, fontsize=12, color=INK, va="center")

    return draw


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
    kind: Annotated[str, typer.Option(help="linebreak or headscan.")] = "linebreak",
    match_id: Annotated[int | None, typer.Option(help="Pick a candidate: match.")] = None,
    frame: Annotated[int | None, typer.Option(help="Pick a candidate: tracking frame.")] = None,
    list_: Annotated[bool, typer.Option("--list", help="Print candidates and stop.")] = False,
    no_video: Annotated[bool, typer.Option(help="Write frames only (no ffmpeg).")] = False,
) -> None:
    if kind not in KINDS:
        raise typer.BadParameter(f"--kind must be one of {KINDS}")
    cfg = load_config(config)
    cands = break_candidates(cfg) if kind == "linebreak" else scan_candidates(cfg)
    if list_:
        with pl.Config(tbl_rows=30):
            typer.echo(cands.head(30))
        return
    if match_id is not None:
        cands = cands.filter(pl.col("match_id") == match_id)
    if frame is not None:
        cands = cands.filter(pl.col("frame") == frame)
    if cands.is_empty():
        raise typer.BadParameter("no candidate matches --match-id/--frame (see --list)")
    row = cands.row(0, named=True)
    build, drawer = (linebreak_frames, draw_linebreak) if kind == "linebreak" else (headscan_frames, draw_headscan)  # fmt: skip
    specs, info = build(cfg, row)
    c = cfg.figures.clip
    name = f"{kind}_{row['match_id']}_{row['frame']}"
    out = cfg.paths.outputs_root / "clips" / name
    n = write_frames(specs, out, drawer(cfg, info), int(c.width_px), int(c.height_px), int(c.dpi))
    typer.echo(f"{n} frames -> {out}")
    if not no_video:
        typer.echo(stitch(out, int(c.fps), out.with_suffix(".mp4")))


if __name__ == "__main__":
    app()
