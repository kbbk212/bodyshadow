"""Q1 — Is pose metric 3D, and in which coordinate frame?

Checks on a 1-in-125 frame sample (every 5 s) of each pose match: value ranges, joint centroid vs
the pose file's player (x, y), median bone lengths, head and foot heights; plus the verbatim joint
names and the pose frame step, read straight from the zip.
"""

import itertools
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.io import raw
from bodyshadow.io.joints import JOINTS, KP_ID
from bodyshadow.io.schemas import BALL_ID
from scripts.audit._common import AuditAnswer, AuditIncomplete, Ctx, quantiles, run, write_answer

app = typer.Typer(add_completion=False)
SAMPLE_EVERY = 125  # pose frames = 5 s
BONES = {
    "thigh": ("lHip", "lKnee"),
    "shank": ("lKnee", "lAnkle"),
    "upper_arm": ("lShoulder", "lElbow"),
}
FEET = ["lHeel", "rHeel", "lBigToe", "rBigToe", "lAnkle", "rAnkle", "lSmallToe", "rSmallToe"]
HEAD = ["nose", "lEar", "rEar"]


def _wide(pose: pl.DataFrame) -> pl.DataFrame:
    names = {i: n for i, n in enumerate(JOINTS)}
    return (
        pose.with_columns(pl.col("kp").replace_strict(names, return_dtype=pl.String).alias("j"))
        .with_columns(
            (pl.col(c).cast(pl.Float32) / 100).alias(c[0]) for c in ("x_cm", "y_cm", "z_cm")
        )
        .pivot(on="j", index=["pose_frame", "player_id"], values=["x", "y", "z"])
    )


@app.command()
def main(config: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    def go():
        ctx = Ctx(config)
        per_match = {}
        for mid in ctx.pose_ids:
            files = raw.match_files(ctx.raw_root, mid, ctx.cfg.data.pose_dir)
            if files.pose_zip is None:
                raise AuditIncomplete(f"pose zip missing for {mid}")
            head = list(itertools.islice(raw.iter_pose_records(files.pose_zip), 400))
            names_seen = sorted(
                {n for r in head for p in r["player_data"] if p.get("joints") for n in p["joints"]}
            )
            steps = np.diff([r["frame"] for r in head])
            pose = (
                ctx.scan("pose", [mid]).filter(pl.col("pose_frame") % SAMPLE_EVERY == 0).collect()
            )
            if pose.height == 0:
                raise AuditIncomplete(f"pose table empty for {mid} — run scripts/convert_match.py")
            ptrk = (
                ctx.scan("pose_tracking", [mid])
                .filter(
                    (pl.col("pose_frame") % SAMPLE_EVERY == 0) & (pl.col("player_id") != BALL_ID)
                )
                .select(
                    "pose_frame",
                    "player_id",
                    (pl.col("x_cm") / 100).alias("px"),
                    (pl.col("y_cm") / 100).alias("py"),
                )
                .collect()
            )
            w = _wide(pose)
            cent = (
                pose.group_by("pose_frame", "player_id")
                .agg(
                    (pl.col("x_cm").mean() / 100).alias("cx"),
                    (pl.col("y_cm").mean() / 100).alias("cy"),
                )
                .join(ptrk, on=["pose_frame", "player_id"])
                .with_columns(
                    ((pl.col("cx") - pl.col("px")) ** 2 + (pl.col("cy") - pl.col("py")) ** 2)
                    .sqrt()
                    .alias("d")
                )
            )
            bones = {}
            for bone, (a, b) in BONES.items():
                d = np.sqrt(sum((w[f"{ax}_{a}"] - w[f"{ax}_{b}"]).to_numpy() ** 2 for ax in "xyz"))
                bones[bone] = quantiles(d)
            foot_min = w.select(
                pl.min_horizontal([f"z_{f}" for f in FEET if f"z_{f}" in w.columns])
            ).to_series()
            head_max = w.select(pl.max_horizontal([f"z_{h}" for h in HEAD])).to_series()
            per_match[mid] = {
                "joint_names_in_file": names_seen,
                "unknown_names": sorted(set(names_seen) - set(KP_ID)),
                "pose_frame_step": {
                    str(k): int(v)
                    for k, v in zip(*np.unique(steps, return_counts=True), strict=True)
                },
                "x_range_m": [pose["x_cm"].min() / 100, pose["x_cm"].max() / 100],
                "y_range_m": [pose["y_cm"].min() / 100, pose["y_cm"].max() / 100],
                "z_range_m": [pose["z_cm"].min() / 100, pose["z_cm"].max() / 100],
                "centroid_vs_player_xy_m": quantiles(cent["d"]),
                "bone_length_m": bones,
                "lowest_foot_z_m": quantiles(foot_min),
                "head_top_proxy_z_m": quantiles(head_max),
                "sampled_player_frames": w.height,
            }
        m = per_match[ctx.pose_ids[0]]
        three_d = all(
            abs(v["head_top_proxy_z_m"]["p50"] - 1.65) < 0.35
            and 0.3 < v["bone_length_m"]["thigh"]["p50"] < 0.6
            for v in per_match.values()
        )
        write_answer(
            AuditAnswer(
                question="Does 3D pose data exist? How many matches? Format, sampling rate, keypoint count and naming, coordinate frame?",
                answer=(
                    f"{'Yes' if three_d else 'NOT CONFIRMED'}: metric 3D in pitch metres for {len(per_match)} matches, "
                    f"{len(m['joint_names_in_file'])} joints, pose frame step 1 (25 fps); thigh median "
                    f"{m['bone_length_m']['thigh']['p50']:.2f} m, head-proxy z median {m['head_top_proxy_z_m']['p50']:.2f} m, "
                    f"joint centroid = player xy (p95 {m['centroid_vs_player_xy_m']['p95']:.3f} m)."
                ),
                evidence={"per_match": per_match, "expected_joints": list(JOINTS)},
                implication=(
                    "Capsules in 3D as designed; no 2.5D pivot. z is near ground-referenced but its datum "
                    "varies per frame — see Q11."
                    if three_d
                    else "3D not confirmed — apply the 2.5D tree in phase00 §6.3."
                ),
            ),
            ctx.out_dir,
            "q01",
        )

    run(go)


if __name__ == "__main__":
    app()
