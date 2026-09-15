"""Smoke plot: one frame of a pose match — players by team, ball, attack arrow, camera footprint,
and which players carry pose joints.

    uv run python -m scripts.smoke_plot --config configs/paths.yaml --match-id 1925299
"""

from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
import typer  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

from bodyshadow.config import load_config  # noqa: E402
from bodyshadow.io import convert, raw  # noqa: E402
from bodyshadow.io.coords import raw_directions  # noqa: E402
from bodyshadow.io.schemas import BALL_ID  # noqa: E402

app = typer.Typer(add_completion=False)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    match_id: Annotated[int, typer.Option()] = 1925299,
    frame: Annotated[
        int | None, typer.Option(help="Tracking frame (even); default = busiest in-play frame")
    ] = None,
) -> None:
    cfg = load_config(config)
    pq = cfg.paths.parquet_root
    meta = raw.read_match_meta(raw.match_files(cfg.paths.raw_root, match_id).match_json)
    players = convert.scan(pq, "players", [match_id]).collect()
    if frame is None:  # the aligned in-play frame with the most joint-bearing players
        phases = (
            convert.scan(pq, "phases", [match_id])
            .select("frame_start", "frame_end")
            .sort("frame_start")
            .collect()
        )
        counts = (
            convert.scan(pq, "pose_tracking", [match_id])
            .filter((pl.col("pose_frame") % 5 == 0) & pl.col("has_joints"))
            .group_by("pose_frame").len()
            .with_columns((pl.col("pose_frame") // 5 * 2).cast(pl.Int32).alias("frame"))
            .collect()
            .sort("frame")
            .join_asof(phases, left_on="frame", right_on="frame_start")
            .filter(pl.col("frame") <= pl.col("frame_end"))
            .sort("len", descending=True)
        )  # fmt: skip
        frame = int(counts["frame"][0])
    pf = frame * 5 // 2
    pt = convert.scan(pq, "pose_tracking", [match_id]).filter(pl.col("pose_frame") == pf).collect()
    fm = convert.scan(pq, "frame_meta", [match_id]).filter(pl.col("frame") == frame).collect()
    ph = (
        convert.scan(pq, "phases", [match_id])
        .filter((pl.col("frame_start") <= frame) & (pl.col("frame_end") >= frame))
        .collect()
    )
    ppl = pt.filter(pl.col("player_id") != BALL_ID).join(players, on="player_id", how="left")
    ball = pt.filter(pl.col("player_id") == BALL_ID)
    period = int(pt["period"][0])

    pitch = Pitch(
        pitch_type="skillcorner",
        pitch_length=meta["pitch_length"],
        pitch_width=meta["pitch_width"],
        line_color="#888",
        pitch_color="white",
    )
    fig, ax = pitch.draw(figsize=(10, 6.8))
    if fm.height and fm["cam_x_tl"][0] is not None:
        r = fm.row(0, named=True)
        xs = [r["cam_x_tl"], r["cam_x_tr"], r["cam_x_br"], r["cam_x_bl"], r["cam_x_tl"]]
        ys = [r["cam_y_tl"], r["cam_y_tr"], r["cam_y_br"], r["cam_y_bl"], r["cam_y_tl"]]
        ax.fill(
            [x / 100 for x in xs],
            [y / 100 for y in ys],
            color="#f1c40f",
            alpha=0.12,
            zorder=1,
            label="camera footprint",
        )
    colours = {meta["home_team"]["id"]: "#1f77b4", meta["away_team"]["id"]: "#d62728"}
    for team_id, g in ppl.group_by("team_id"):
        tid = team_id[0]
        c = colours.get(tid, "#555")
        with_j = g.filter(pl.col("has_joints"))
        without = g.filter(~pl.col("has_joints"))
        ax.scatter(
            with_j["x_cm"] / 100,
            with_j["y_cm"] / 100,
            s=110,
            c=c,
            edgecolors="black",
            linewidths=1.6,
            zorder=3,
        )
        ax.scatter(
            without["x_cm"] / 100,
            without["y_cm"] / 100,
            s=110,
            facecolors="none",
            edgecolors=c,
            linewidths=1.6,
            zorder=3,
        )
    ax.scatter(ball["x_cm"] / 100, ball["y_cm"] / 100, s=40, c="black", zorder=4, label="ball")
    if ph.height:
        att = int(ph["team_in_possession_id"][0])
        d = raw_directions(meta).filter((pl.col("period") == period) & (pl.col("team_id") == att))[
            "raw_dir"
        ][0]
        ax.annotate(
            "",
            xy=(20 * d, 38),
            xytext=(0, 38),
            arrowprops={"arrowstyle": "->", "color": colours.get(att, "k"), "lw": 2},
        )
        ax.text(0, 40, "attack direction (team in possession)", ha="center", fontsize=8)
    ax.set_title(
        f"match {match_id}, frame {frame} (pose frame {pf}), period {period} — "
        "filled = has pose joints, hollow = no joints",
        fontsize=9,
    )
    out = cfg.root / "docs" / "figures" / "audit" / "smoke.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    typer.echo(f"wrote {out}")


if __name__ == "__main__":
    app()
