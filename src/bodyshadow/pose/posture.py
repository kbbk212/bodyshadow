"""Body positions from the cleaned pose (phase 7k, `docs/phase7k_analysis_plan.md` §2).

Every measure is computed from `pose_clean` (5 Hz, ground-anchored, normalised). `d` is the
horizontal unit vector from the defender's `midHip` to a target (the carrier at a moment, the ball
on the still frames of the gate); `L` is the player's median thigh plus median shank length. A
missing joint gives a null, never zero.

    p1 side-on       |cos| of hip line vs d (0 square, 1 side-on)
    p2 crouch        1 - z(midHip) / L
    p3 lean          horizontal offset of neck from midHip along d / 3D midHip-neck distance
    p4 stance width  horizontal lAnkle-rAnkle distance / L
    p5 stagger       |cos| of ankle line vs d
    p6 twist         angle between shoulder line and hip line, folded to 0-90 degrees
    p7 facing        cos of the `occlusion` body facing vs d
    knee             mean hip-knee-ankle angle, degrees (arm only)
"""

import numpy as np
import polars as pl

from bodyshadow.io.joints import JOINTS

CM_PER_M = 100.0
JOINT_NAMES = (
    "midHip", "lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle", "lShoulder", "rShoulder",
    "neck",
)  # fmt: skip
MEASURES = ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
FRESH = ("p1", "p2", "p3", "p4", "p5", "p6")
LEG_BONES = ("l_thigh", "r_thigh", "l_shank", "r_shank")


def wide_joints(pose: pl.DataFrame) -> pl.DataFrame:
    """`frame, player_id` plus `x_<joint>, y_<joint>, z_<joint>` in metres; missing joint = null."""
    out = pose.select("frame", "player_id").unique()
    for name in JOINT_NAMES:
        j = pose.filter(pl.col("kp") == JOINTS.index(name)).select(
            "frame",
            "player_id",
            *[(pl.col(f"{a}_cm").cast(pl.Float32) / CM_PER_M).alias(f"{a}_{name}") for a in "xyz"],
        )
        out = out.join(j, on=["frame", "player_id"], how="left")
    return out


def leg_lengths(medians: pl.DataFrame) -> pl.DataFrame:
    """`player_id, leg_m`: mean of left and right thigh plus mean of left and right shank."""
    wide = medians.with_columns(pl.col("bone").cast(pl.String)).filter(
        pl.col("bone").is_in(LEG_BONES)
    )
    per = wide.group_by("player_id").agg(
        pl.col("median_m").filter(pl.col("bone").str.ends_with("thigh")).mean().alias("t"),
        pl.col("median_m").filter(pl.col("bone").str.ends_with("shank")).mean().alias("s"),
    )
    return per.select("player_id", (pl.col("t") + pl.col("s")).cast(pl.Float32).alias("leg_m"))


def _xyz(df: pl.DataFrame, name: str) -> np.ndarray:
    cols = [df[f"{a}_{name}"].cast(pl.Float64).fill_null(np.nan).to_numpy() for a in "xyz"]
    return np.column_stack(cols)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, v / n, np.nan)


def _angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    u, v = _unit(a - b), _unit(c - b)
    return np.degrees(np.arccos(np.clip((u * v).sum(axis=1), -1.0, 1.0)))


def body_measures(rows: pl.DataFrame) -> pl.DataFrame:
    """Add `p1..p7, knee` to `rows`, which carries the wide joints, `tx, ty`, `leg_m` and `fc, fs`.

    `tx, ty` is the target in the pose's normalised frame; `fc, fs` the measured facing (nullable).
    """
    hip, neck = _xyz(rows, "midHip"), _xyz(rows, "neck")
    target = rows.select(
        pl.col("tx").cast(pl.Float64).fill_null(np.nan),
        pl.col("ty").cast(pl.Float64).fill_null(np.nan),
    ).to_numpy()
    leg = rows["leg_m"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    d = _unit(target - hip[:, :2])
    hline = _unit((_xyz(rows, "rHip") - _xyz(rows, "lHip"))[:, :2])
    aline = (_xyz(rows, "rAnkle") - _xyz(rows, "lAnkle"))[:, :2]
    sline = _unit((_xyz(rows, "rShoulder") - _xyz(rows, "lShoulder"))[:, :2])
    torso = neck - hip
    with np.errstate(invalid="ignore", divide="ignore"):
        p3 = (torso[:, :2] * d).sum(axis=1) / np.linalg.norm(torso, axis=1)
        p2 = 1.0 - hip[:, 2] / leg
        p4 = np.linalg.norm(aline, axis=1) / leg
    p1 = np.abs((hline * d).sum(axis=1))
    p5 = np.abs((_unit(aline) * d).sum(axis=1))
    p6 = np.degrees(np.arccos(np.clip(np.abs((sline * hline).sum(axis=1)), 0.0, 1.0)))
    face = rows.select(
        pl.col("fc").cast(pl.Float64).fill_null(np.nan),
        pl.col("fs").cast(pl.Float64).fill_null(np.nan),
    ).to_numpy()
    p7 = (face * d).sum(axis=1)
    knee = 0.5 * (
        _angle_at(_xyz(rows, "lHip"), _xyz(rows, "lKnee"), _xyz(rows, "lAnkle"))
        + _angle_at(_xyz(rows, "rHip"), _xyz(rows, "rKnee"), _xyz(rows, "rAnkle"))
    )
    vals = {"p1": p1, "p2": p2, "p3": p3, "p4": p4, "p5": p5, "p6": p6, "p7": p7, "knee": knee}
    return rows.with_columns(
        pl.Series(k, v.astype(np.float32)).fill_nan(None) for k, v in vals.items()
    )


def still_changes(rows: pl.DataFrame, still_speed: float, step: int) -> pl.DataFrame:
    """Absolute change of each measure between consecutive frames of one still, usable player.

    `rows` carries `frame, player_id, speed, usable` and `p1..p7`. Both frames must qualify.
    """
    ok = rows.filter(pl.col("usable") & (pl.col("speed") < still_speed)).sort("player_id", "frame")
    gap = pl.col("frame") - pl.col("frame").shift(1).over("player_id")
    return (
        ok.select(
            "player_id",
            gap.alias("gap"),
            *[(pl.col(m) - pl.col(m).shift(1).over("player_id")).abs().alias(m) for m in MEASURES],
        )
        .filter(pl.col("gap") == step)
        .drop("gap")
    )
