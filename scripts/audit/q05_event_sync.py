"""Q5 — Event indexing, sync tolerance, and SkillCorner's normalisation handedness.

For every pass (player_possession ending in a pass): the event's end location (the passer at
release, attack-normalised) vs the tracked passer and ball at `frame_end`, after OUR normalisation of
tracking. Two hypotheses: 180° rotation (x, y both flipped — ours) vs mirror (x flipped only). Then
the frame offset that minimises the event–ball distance. Also checks that, per possession, the
attacking team's centroid moves toward +x on average after normalisation (step 19).
"""

from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.io import raw
from bodyshadow.io.coords import raw_directions
from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, quantiles, run, write_answer

app = typer.Typer(add_completion=False)
OFFSETS = range(-10, 11)


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        rot, mir, offset_best, centroid_ok = [], [], [], []
        for mid in ctx.match_ids:
            meta = raw.read_match_meta(raw.match_files(ctx.raw_root, mid).match_json)
            dirs = raw_directions(meta)
            ev = (
                ctx.scan("events", [mid])
                .filter(
                    (pl.col("event_type") == "player_possession") & (pl.col("end_type") == "pass")
                )
                .select("period", "frame_end", "player_id", "team_id", "x_end_cm", "y_end_cm")
                .collect()
                .join(dirs, on=["period", "team_id"])
                .drop_nulls(["x_end_cm", "y_end_cm", "player_id"])
            )
            if ev.height == 0:
                raise AuditIncomplete(f"no passes in match {mid}")
            trk = ctx.scan("tracking", [mid]).select("frame", "player_id", "x_cm", "y_cm").collect()
            ball = (
                ctx.scan("ball", [mid])
                .select("frame", pl.col("x_cm").alias("bx"), pl.col("y_cm").alias("by"))
                .collect()
            )
            j = ev.join(trk, left_on=["frame_end", "player_id"], right_on=["frame", "player_id"])
            s = j["raw_dir"].cast(pl.Float32)
            tx, ty = (
                j["x_cm"].cast(pl.Float32) * s,
                j["y_cm"].cast(pl.Float32) * s,
            )  # our normalisation
            ex, ey = j["x_end_cm"].cast(pl.Float32), j["y_end_cm"].cast(pl.Float32)
            rot.append((((tx - ex) ** 2 + (ty - ey) ** 2).sqrt() / 100).to_numpy())
            mir.append(
                (((tx - ex) ** 2 + (j["y_cm"].cast(pl.Float32) - ey) ** 2).sqrt() / 100).to_numpy()
            )
            # event end vs ball at frame_end + offset (rotation hypothesis)
            med = {}
            for off in OFFSETS:
                jb = ev.with_columns((pl.col("frame_end") + off).alias("f")).join(
                    ball, left_on="f", right_on="frame"
                )
                sb = jb["raw_dir"].cast(pl.Float32)
                d = (((jb["bx"].cast(pl.Float32) * sb - jb["x_end_cm"]) ** 2
                      + (jb["by"].cast(pl.Float32) * sb - jb["y_end_cm"]) ** 2).sqrt() / 100)  # fmt: skip
                med[off] = float(d.median())
            offset_best.append(min(med, key=med.get))
            # attacking team moves toward +x within each phase, after normalisation
            ph = (
                ctx.scan("phases", [mid])
                .select(
                    "phase_index", "period", "frame_start", "frame_end", "team_in_possession_id"
                )
                .collect()
            )
            players = ctx.scan("players", [mid]).select("player_id", "team_id").collect()
            t2 = (
                ctx.scan("tracking", [mid])
                .filter(pl.col("frame") % 5 == 0)
                .select("frame", "player_id", "x_cm")
                .collect()
                .join(players, on="player_id")
            )
            for r in ph.iter_rows(named=True):
                if r["frame_end"] - r["frame_start"] < 30:
                    continue
                sign = dirs.filter(
                    (pl.col("period") == r["period"])
                    & (pl.col("team_id") == r["team_in_possession_id"])
                )["raw_dir"][0]
                seg = t2.filter(
                    pl.col("frame").is_between(r["frame_start"], r["frame_end"])
                    & (pl.col("team_id") == r["team_in_possession_id"])
                )
                c = (
                    seg.group_by("frame")
                    .agg(pl.col("x_cm").mean())
                    .sort("frame")["x_cm"]
                    .to_numpy()
                )
                if c.size >= 2:
                    centroid_ok.append(np.sign((c[-1] - c[0]) * sign))
        rot_a, mir_a = np.concatenate(rot), np.concatenate(mir)
        handed = "rotation" if np.median(rot_a) <= np.median(mir_a) else "mirror"
        share_fwd = float(np.mean(np.array(centroid_ok) > 0))
        write_answer(
            AuditAnswer(
                question="Are dynamic events frame-indexed or timestamp-indexed? What is the sync tolerance to tracking?",
                answer=(
                    f"Frame-indexed (frame_start/frame_end on the 10 fps clock). Event end vs tracked passer: "
                    f"median {np.median(rot_a):.2f} m under rotation vs {np.median(mir_a):.2f} m under mirror "
                    f"-> SkillCorner normalises by {handed}; best event->ball frame offset median "
                    f"{int(np.median(offset_best))} (per-match {sorted(set(offset_best))})."
                ),
                evidence={
                    "frame_fields": ["frame_start", "frame_end", "time_start", "time_end"],
                    "n_passes": int(rot_a.size),
                    "passer_dist_rotation_m": quantiles(rot_a, (0.5, 0.9, 0.95)),
                    "passer_dist_mirror_m": quantiles(mir_a, (0.5, 0.9, 0.95)),
                    "best_ball_offset_per_match": offset_best,
                    "phases_attack_centroid_toward_plus_x_share": share_fwd,
                    "n_phases_checked": len(centroid_ok),
                },
                implication=(
                    f"data.event_y_mirror = {handed == 'mirror'}; sync_window_frames covers "
                    f"|offset| <= {max(abs(o) for o in offset_best)}; our flip rule sends the attacking "
                    f"team toward +x in {share_fwd:.0%} of phases (>= 30 frames)."
                ),
            ),
            ctx.out_dir,
            "q05",
        )

    run(go)


if __name__ == "__main__":
    app()
