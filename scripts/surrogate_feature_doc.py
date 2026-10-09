"""Render `docs/phase6_features.md` from the feature registry and the built tables (phase 6a).

    uv run python -m scripts.surrogate_feature_doc --config configs/paths.yaml

The dictionary comes from `surrogate.features.FEATURES` and nothing else, so the document cannot
drift from the code. The table sections read `surrogate_features` and `surrogate_train` (run
`scripts.build_surrogate_features --targets` first); they are skipped when those are missing.
"""

from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
import typer

from bodyshadow.config import Config, load_config
from bodyshadow.io.convert import scan
from bodyshadow.surrogate.features import FAMILIES, FEATURES
from bodyshadow.surrogate.targets import attach_targets

app = typer.Typer(add_completion=False)
OUT = Path("docs/phase6_features.md")

LEAKAGE = [
    ("No feature reads `pose`, `pose_clean`, `occlusion`, `delta_v`, or `hits_store`.",
     "`test_leakage.py::test_feature_code_names_no_pose_table`, "
     "`::test_reads_only_its_own_match_and_2d_tables` (every table read is recorded)"),
    ("No `player_id`, `team_id`, `match_id` among features (they are group keys only).",
     "`test_leakage.py::test_no_forbidden_columns`"),
    ("No target encoding or any statistic computed across the training set inside feature "
     "building.", "`test_leakage.py::test_reads_only_its_own_match_and_2d_tables` (a match's "
     "features read only that match's tables; no fitted transform exists in 6a)"),
    ("`canonical_omega` uses only the tracked position, the ball, and the fixed canonical body.",
     "`test_leakage.py::test_canonical_features_read_only_position_and_ball`, "
     "`test_surrogate_features.py::test_canonical_omega_matches_geometry_engine`"),
    ("Centred derivative windows use tracking only — available at inference time on any "
     "tracking match, so allowed.", "`test_kinematics.py` (input is a positions table; "
     "`::test_derivatives_do_not_cross_a_gap`)"),
    ("The feature builder runs successfully on a match that has no pose file at all.",
     "`test_leakage.py::test_runs_without_pose_table`, `::test_features_independent_of_pose` "
     "(identical output with the pose tables deleted)"),
]  # fmt: skip

DEVIATIONS = [
    "**Keepers are not rows.** Phase 5 treats the keeper as a point, never a body, so there is no "
    "body quantity to predict for them (they are still in the density features as teammates).",
    "**`oop_phase_type` dropped.** In all 20 matches SkillCorner's out-of-possession phase type is "
    "a one-to-one relabel of the in-possession one (build_up = high_block, create = medium_block, "
    "finish = low_block, ...): a duplicate column, not information.",
    "**Two 2D features added**: `canonical_width_m` (baseline B2 for width, which 6b needs anyway) "
    "and `ball_base_value` (the 5a location term; `dV` scales with it). Both are fixed functions "
    "of the tracked ball and position.",
    "**Facing target is relative to the tracked defender->ball direction** (`facing_rel_cos/sin`), "
    "the direction §H will rotate the canonical body by, not the pose-file one.",
    '**New config keys**: `surrogate.heading_hold_s` (the plan\'s "up to 1 s"), '
    "`surrogate.penalty_area_depth_m` / `penalty_area_width_m` (for `ball_zone`; in "
    "`surrogate.yaml` because `pitch` is hashed by phases 3-5 and would invalidate them).",
    "**Everything at 5 Hz is stored for all 20 matches** (`surrogate_features`), so 6b's "
    "application and covariate-shift check read features instead of rebuilding them.",
]


def _fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:,.3f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _table(df: pl.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join(
        "| " + " | ".join(_fmt(v) for v in row) + " |\n" for row in df.iter_rows()
    )


def dictionary() -> str:
    out = []
    for fam in FAMILIES:
        rows = [(n, s) for n, s in FEATURES.items() if s.family == fam]
        out.append(f"### {fam} ({len(rows)})\n\n| feature | kind | units | definition | from |\n"
                   "|---|---|---|---|---|\n")  # fmt: skip
        for n, s in rows:
            desc = s.description.replace("|", r"\|")  # a pipe would end the table cell
            out.append(f"| `{n}` | {s.kind} | {s.units} | {desc} | {s.source} |\n")
        out.append("\n")
    return "".join(out)


def feature_tables(cfg: Config) -> str:
    root = cfg.paths.derived_root
    feats = scan(root, "surrogate_features")
    per = (
        feats.group_by("match_id")
        .agg(
            pl.len().alias("defender_frames"),
            pl.col("player_id").n_unique().alias("players"),
            pl.col("in_camera_view").mean().alias("in_camera"),
            pl.col("is_detected").mean().alias("detected"),
            (pl.col("canonical_omega") > 0).mean().alias("canonical_omega>0"),
        )
        .sort("match_id")
        .collect()
    )
    pose = [int(m) for m in cfg.data.pose_match_ids]
    is_pose = pl.col("match_id").is_in(pose)
    per = per.with_columns(
        pl.col("match_id").cast(pl.String),
        pl.when(is_pose).then(pl.lit("yes")).otherwise(pl.lit("")).alias("pose"),
    )
    tot = per.select(pl.len().alias("matches"), pl.col("defender_frames").sum()).row(0)
    nulls = (
        feats.select([pl.col(n).null_count().alias(n) for n in FEATURES])
        .collect()
        .transpose(include_header=True, header_name="feature", column_names=["nulls"])
        .filter(pl.col("nulls") > 0)
        .with_columns((pl.col("nulls") / tot[1]).alias("share"))
    )
    return (
        f"**{tot[1]:,} defender-frames over {tot[0]} matches** at "
        f"{int(cfg.stream.subsample_hz)} Hz. Per match:\n\n"
        + _table(per)
        + "\nMissing values (null, never NaN; XGBoost treats them natively):\n\n"
        + _table(nulls)
    )


def training_section(cfg: Config) -> str:
    root = cfg.paths.derived_root
    ids = [int(m) for m in cfg.data.pose_match_ids]
    rows = []
    for mid in ids:
        feats = scan(root, "surrogate_features", [mid])
        _, c = attach_targets(feats, scan(root, "occlusion", [mid]), scan(root, "delta_v", [mid]))
        train = scan(root, "surrogate_train", [mid]).collect()
        path = root / "surrogate_train" / f"match_id={mid}" / "part-0.parquet"
        rows.append(
            {
                "match_id": str(mid),
                "feature rows (5 Hz)": c["feature_rows"],
                "no target (no pose)": c["features_without_target"],
                "unusable body": c["dropped_unusable_body"],
                "usable (5 Hz)": c["usable"],
                "train rows (2 Hz)": train.height,
                "players": train["player_id"].n_unique(),
                "omega > 0": int((train["omega"] > 0).sum()),
                "shooting zone (dV)": int(train["in_delta_v"].sum()),
                "MB": round(path.stat().st_size / 2**20, 2),
            }
        )
    tab = pl.DataFrame(rows)
    gap = position_gap(cfg, ids)
    dv = scan(root, "surrogate_train", ids).select("dV", "in_delta_v").collect()
    n_dv = int(dv["in_delta_v"].sum())
    close = float(cfg.value.close_range_dv)
    n_big = int((dv["dV"].abs() > close).sum())
    return (
        _table(tab)
        + "\n`no target` = tracking defender-frames whose player has no pose row at that frame "
        "(pose follows the camera); targets without a feature row are keepers and defenders the "
        "two files place on opposite sides of the 30 m radius. Training rows are thinned to "
        f"{cfg.surrogate.train_hz} Hz per player (nearest frame to each 0.5 s tick; spacing "
        "0.4/0.6 s on the 10 fps clock).\n\n"
        "**Features and targets do not see the same position.** Features use the tracking "
        "file, the only thing a tracking-only match has; targets come from the pose file. On the "
        "training rows the two place the defender this far apart — much closer than Phase 0 O3's "
        "0.27 m median / 2.3 m p95 over *all* players, because pose exists only for players the "
        "camera sees, and those are tracked well:\n\n"
        + _table(gap)
        + "\nNear the ball the gap is about a body's width: noise the surrogate cannot remove, "
        "and a ceiling on what it can recover there.\n\n"
        "**The rows that carry xGPpos are rare.** Phase 5 found the per-defender ranking is "
        f"carried by frames with |dV| > `value.close_range_dv` ({close}). The training table "
        f"holds **{n_big}** of them, of {n_dv:,} shooting-zone rows: whatever 6b reports for dV, "
        "its informative part rests on that sample.\n"
    )


def position_gap(cfg: Config, ids: list[int]) -> pl.DataFrame:
    root = cfg.paths.derived_root
    train = scan(root, "surrogate_train", ids).select(
        "match_id", "frame", "player_id", "x_m", "y_m", "dist_ball"
    )
    pose = scan(root, "pose_coverage", ids).select(
        "match_id", "frame", "player_id",
        (pl.col("x_cm").cast(pl.Float32) / 100).alias("px"),
        (pl.col("y_cm").cast(pl.Float32) / 100).alias("py"),
    )  # fmt: skip
    gap = ((pl.col("x_m") - pl.col("px")) ** 2 + (pl.col("y_m") - pl.col("py")) ** 2).sqrt()
    d = (
        train.join(pose, on=["match_id", "frame", "player_id"])
        .select(gap.alias("gap"), "dist_ball")
        .drop_nulls()
        .collect()
    )
    rows = []
    for name, sub in (
        ("all training rows", d),
        ("defender < 2 m from the ball", d.filter(pl.col("dist_ball") < 2.0)),
    ):
        q = np.percentile(sub["gap"].to_numpy(), [50, 90, 95, 99])
        rows.append(
            {
                "rows": name,
                "n": sub.height,
                "median_m": q[0],
                "p90_m": q[1],
                "p95_m": q[2],
                "p99_m": q[3],
            }  # fmt: skip
        )
    return pl.DataFrame(rows)


def render(cfg: Config) -> str:
    built = (cfg.paths.derived_root / "surrogate_train").exists()
    parts = [
        "# Phase 6a — the 2D feature set\n\n",
        "Generated by `scripts/surrogate_feature_doc.py` from the registry "
        "`bodyshadow.surrogate.features.FEATURES` and the built tables. Every feature is computed "
        "from the 10 fps tracking file, `frame_meta`, `phases` and our `sequences` — identically "
        "for the two pose matches (training) and the 18 tracking-only ones (application).\n\n",
        "**Rows**: one per 5 Hz frame owned by a sequence, per outfield player of the defending "
        "team within `stream.defender_radius_m` of the tracked ball (Phase 1's filter, on "
        "tracking positions). Positions are normalised: the attacking team attacks toward +x, the "
        "defended goal is at x = +L/2.\n\n",
        f"## 1. Features ({len(FEATURES)})\n\n",
        "Categoricals are one-hot encoded for XGBoost (`features.as_matrix`); booleans are 0/1. "
        "`KEY_COLS` and `AUX_COLS` (`period, sequence_id, possession_id, team_id, t_s, x_m, y_m, "
        "ball_x_m, ball_y_m`) are stored beside them as row identity, CV groups and plot aids — "
        "never inputs.\n\n",
        dictionary(),
    ]
    if built:
        parts += [
            "## 2. The feature table\n\n",
            feature_tables(cfg),
            "\n## 3. The training table (pose matches)\n\n",
            training_section(cfg),
        ]
    parts += [
        "\n## 4. Leakage checklist\n\n| | item | test |\n|---|---|---|\n",
        *[f"| [x] | {item} | {test} |\n" for item, test in LEAKAGE],
        "\n## 5. Deviations from the plan\n\n",
        *[f"- {d}\n" for d in DEVIATIONS],
    ]
    return "".join(parts)


@app.command()
def main(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Entry config YAML.")],
) -> None:
    cfg = load_config(config)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(cfg), encoding="utf-8", newline="\n")
    typer.echo(f"wrote {OUT}")


if __name__ == "__main__":
    app()
