"""Q11 — The pose z ground datum: how much does "height above the pitch" wobble?

Per player-frame (25 fps), m = the lowest foot-joint z. Its rolling median over `pose.ground_window_s`
within each contiguous run is the slowly varying offset o; `m - o` is the fast jitter, and
`o - median(o per player)` is the slow drift. The §6.3 rule: drift p95 <= 5 cm -> anchoring is
COSMETIC, else REQUIRED. Headers (`is_header` events) check that a rolling anchor preserves jumps.
"""

from pathlib import Path
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import typer  # noqa: E402

from bodyshadow.io.joints import FOOT_JOINTS, KP_ID, kp_ids  # noqa: E402
from scripts.audit._common import (  # noqa: E402
    AuditAnswer,
    AuditIncomplete,
    Ctx,
    quantiles,
    run,
    write_answer,
)

app = typer.Typer(add_completion=False)
DRIFT_RULE_M = 0.05


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        win = int(round(ctx.cfg.pose.ground_window_s * ctx.cfg.data.pose_fps))
        feet = kp_ids(list(FOOT_JOINTS))
        all_rows, header_rows, traces = [], [], []
        for mid in ctx.pose_ids:
            m = (
                ctx.scan("pose", [mid])
                .filter(pl.col("kp").is_in(feet))
                .group_by("pose_frame", "player_id")
                .agg((pl.col("z_cm").min().cast(pl.Float32) / 100).alias("m"))
                .sort("player_id", "pose_frame")
                .collect(engine="streaming")
            )
            if m.height == 0:
                raise AuditIncomplete(f"no foot joints for {mid}")
            m = (
                m.with_columns(
                    (pl.col("pose_frame").diff().over("player_id") != 1)
                    .fill_null(True)
                    .cum_sum()
                    .over("player_id")
                    .alias("run")
                )
                .with_columns(
                    pl.col("m")
                    .rolling_median(window_size=win, center=True, min_samples=max(3, win // 3))
                    .over("player_id", "run")
                    .alias("o")
                )
                .with_columns(pl.col("o").median().over("player_id").alias("o_player"))
                .with_columns(
                    (pl.col("m") - pl.col("o")).alias("jitter"),
                    (pl.col("o") - pl.col("o_player")).alias("drift"),
                )
                .with_columns(pl.lit(mid).alias("match_id"))
            )
            all_rows.append(
                m.select("match_id", "player_id", "pose_frame", "m", "o", "jitter", "drift")
            )
            top = (
                m.group_by("player_id")
                .len()
                .sort("len", descending=True)["player_id"][:2]
                .to_list()
            )
            for pid in top:
                seg = m.filter(pl.col("player_id") == pid).head(3000)
                traces.append((mid, pid, seg))
            # headers: head height during the header vs the player's typical head height, raw vs anchored
            hd = (
                ctx.scan("events", [mid])
                .filter(pl.col("is_header").fill_null(False))
                .select("player_id", (pl.col("frame_end") * 5 // 2).cast(pl.Int32).alias("pf"))
                .collect()
            )
            if hd.height:
                nose = (
                    ctx.scan("pose", [mid])
                    .filter(pl.col("kp") == KP_ID["nose"])
                    .select(
                        "pose_frame",
                        "player_id",
                        (pl.col("z_cm").cast(pl.Float32) / 100).alias("zn"),
                    )
                    .collect(engine="streaming")
                    .join(
                        m.select("pose_frame", "player_id", "o"),
                        on=["pose_frame", "player_id"],
                        how="left",
                    )
                    .with_columns((pl.col("zn") - pl.col("o")).alias("zn_anch"))
                )
                typical = nose.group_by("player_id").agg(
                    pl.col("zn").median().alias("zn_med"),
                    pl.col("zn_anch").median().alias("za_med"),
                )
                win_rows = hd.with_columns(
                    pl.int_ranges(pl.col("pf") - 12, pl.col("pf") + 13).alias("pose_frame")
                ).explode("pose_frame")
                h = (
                    win_rows.join(nose, on=["pose_frame", "player_id"])
                    .group_by("pf", "player_id")
                    .agg(
                        pl.col("zn").max().alias("peak_raw"),
                        pl.col("zn_anch").max().alias("peak_anch"),
                    )
                    .join(typical, on="player_id")
                    .with_columns(
                        (pl.col("peak_raw") - pl.col("zn_med")).alias("rise_raw"),
                        (pl.col("peak_anch") - pl.col("za_med")).alias("rise_anch"),
                    )
                )
                header_rows.append(h)
        z = pl.concat(all_rows)
        drift_abs = z["drift"].abs()
        drift_p95 = float(drift_abs.quantile(0.95))
        hdr = pl.concat(header_rows) if header_rows else pl.DataFrame()

        fig, axes = plt.subplots(len(traces), 1, figsize=(10, 2.1 * len(traces)), sharex=False)
        for ax, (mid, pid, seg) in zip(np.atleast_1d(axes), traces, strict=True):
            t = (seg["pose_frame"] - seg["pose_frame"][0]).to_numpy() / 25
            ax.plot(
                t, seg["m"].to_numpy() * 100, lw=0.4, color="#9aa5b1", label="lowest foot joint z"
            )
            ax.plot(
                t,
                seg["o"].to_numpy() * 100,
                lw=1.2,
                color="#c0392b",
                label=f"rolling median ({win} frames)",
            )
            ax.set_ylabel("cm")
            ax.set_title(f"match {mid}, player {pid}", fontsize=9)
        np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper right")
        np.atleast_1d(axes)[-1].set_xlabel(
            "seconds since the player's first joint-bearing frame (first 3,000 such frames; gaps drawn as straight lines)"
        )
        fig.tight_layout()
        fig_path = ctx.fig_dir / "z_datum.png"
        fig.savefig(fig_path, dpi=120)
        plt.close(fig)

        verdict = "COSMETIC" if drift_p95 <= DRIFT_RULE_M else "REQUIRED"
        evidence = {
            "player_frames": z.height,
            "lowest_foot_z_m": quantiles(z["m"], (0.05, 0.5, 0.95)),
            "offset_m": quantiles(z["o"], (0.05, 0.5, 0.95)),
            "abs_jitter_m": quantiles(z["jitter"].abs(), (0.5, 0.9, 0.95)),
            "abs_drift_m": quantiles(drift_abs, (0.5, 0.9, 0.95)),
            "per_player_median_offset_m": quantiles(
                z.group_by("match_id", "player_id").agg(pl.col("o").median())["o"],
                (0.05, 0.5, 0.95),
            ),
            "window_frames": win,
            "headers": {
                "n": hdr.height,
                "rise_raw_m": quantiles(hdr["rise_raw"]) if hdr.height else None,
                "rise_anchored_m": quantiles(hdr["rise_anch"]) if hdr.height else None,
            },
            "rule": f"drift p95 <= {DRIFT_RULE_M} m -> COSMETIC else REQUIRED",
        }
        write_answer(
            AuditAnswer(
                question="Stability of the pose z datum over a full match and during jumps/headers (O5).",
                answer=(
                    f"Lowest foot joint z median {evidence['lowest_foot_z_m']['p50'] * 100:.1f} cm; per-frame jitter "
                    f"|m - o| p90 {evidence['abs_jitter_m']['p90'] * 100:.1f} cm; slow drift p95 {drift_p95 * 100:.1f} cm "
                    f"-> ground anchoring {verdict}."
                    + (
                        f" Header head-rise median {evidence['headers']['rise_raw_m']['p50'] * 100:.0f} cm raw vs "
                        f"{evidence['headers']['rise_anchored_m']['p50'] * 100:.0f} cm anchored ({hdr.height} headers)."
                        if hdr.height
                        else ""
                    )
                ),
                evidence=evidence,
                figures=[ctx.rel(fig_path)],
                implication=(
                    f"pose.ground_anchor = rolling ({win}-frame window) — {verdict.lower()}; "
                    "anchoring on/off remains a Phase 5b sensitivity axis."
                ),
            ),
            ctx.out_dir,
            "q11",
        )

    run(go)


if __name__ == "__main__":
    app()
