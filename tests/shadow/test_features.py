"""Phase 4a: body features and the wide modelling table.

The load-bearing test here is `test_slot_order_independent_of_width`: if the body could change
which defenders the models see, the comparison in 4b would be between two different questions.
"""

import numpy as np
import polars as pl
import pytest
from pose_synth import KP_NAMES, walk

from bodyshadow.shadow import features as feat
from bodyshadow.shadow.lane import Lane, lane_features, select_slots

KPI = {n: i for i, n in enumerate(KP_NAMES)}
BALL = np.array([0.0, 0.0], dtype=np.float32)
RECEIVER = np.array([20.0, 0.0], dtype=np.float32)
LANE = Lane.between(BALL, RECEIVER, 15.0)


def bodies_at(positions, yaw=None) -> np.ndarray:
    """Synthetic bodies at `(x, y)`, optionally rotated by `yaw` radians about their own hips."""
    kp = walk(1, players=len(positions))[0]
    for i, (x, y) in enumerate(positions):
        centre = kp[i, KPI["midHip"], :2].copy()
        if yaw is not None:
            c, s = np.cos(yaw[i]), np.sin(yaw[i])
            rel = kp[i, :, :2] - centre
            kp[i, :, 0] = centre[0] + c * rel[:, 0] - s * rel[:, 1]
            kp[i, :, 1] = centre[1] + s * rel[:, 0] + c * rel[:, 1]
        kp[i, :, 0] += x - kp[i, KPI["midHip"], 0]
        kp[i, :, 1] += y - kp[i, KPI["midHip"], 1]
    return kp


def lane_rows(cfg, positions) -> pl.DataFrame:
    xy = np.asarray(positions, dtype=np.float32).reshape(-1, 2)
    return lane_features(LANE, xy, np.zeros_like(xy), np.arange(1, xy.shape[0] + 1), cfg)


def body_rows(cfg, positions, yaw=None, band=(0.0, 2.2)) -> pl.DataFrame:
    lf = lane_rows(cfg, positions)
    kp = bodies_at(positions, yaw)
    return feat.body_features(
        LANE, kp, KP_NAMES, lf["player_id"].to_numpy(), lf["side"].to_numpy(), band, cfg
    )


def test_body_features_measure_a_plausible_width(tmp_cfg):
    out = body_rows(tmp_cfg, [(10.0, 1.0)])
    assert 0.3 < out["width_union_m"][0] < 1.2
    assert out["width_union_m"][0] <= out["width_extent_m"][0] + 1e-6
    assert out["body_usable"][0]


def test_orientation_square_vs_side_on(tmp_cfg):
    """Orientation and width carry different information, and the wider one is the side-on body.

    The synthetic body faces +x and the lane runs along +x. Facing the lane (`|cos_phi| = 1`) puts
    the shoulders *along* the lane, so the silhouette across it is the body's thickness (~0.34 m);
    turning side-on to the lane presents the shoulder width (~0.53 m) instead. A model that knows
    only `cos_phi` cannot infer the width, and vice versa.
    """
    square = body_rows(tmp_cfg, [(10.0, 2.0)], yaw=np.array([np.pi / 2]))
    side_on = body_rows(tmp_cfg, [(10.0, 2.0)], yaw=np.array([0.0]))
    assert abs(square["cos_phi"][0]) > 0.9  # chest toward the lane
    assert abs(side_on["cos_phi"][0]) < 0.2  # shoulder toward the lane
    assert side_on["width_union_m"][0] > square["width_union_m"][0] + 0.1


def test_ground_band_ignores_raised_arms(tmp_cfg):
    kp = bodies_at([(10.0, 1.0)])
    kp[0, KPI["lWrist"], 1] += 0.7  # arm out sideways at shoulder height
    kp[0, KPI["lElbow"], 1] += 0.35
    args = (LANE, kp, KP_NAMES, np.array([1]), np.array([1.0], dtype=np.float32))
    full = feat.body_features(*args, (0.0, 2.2), tmp_cfg)
    ground = feat.body_features(*args, (0.0, 0.6), tmp_cfg)
    assert ground["width_union_m"][0] < full["width_union_m"][0]
    assert ground["width_union_m"][0] > 0


def test_unusable_body_gives_null_width(tmp_cfg):
    kp = bodies_at([(10.0, 1.0), (12.0, -1.0)])
    kp[1, KPI["lHip"]] = np.nan  # a thigh is gone: phase 2's usability rule fails
    out = feat.body_features(
        LANE, kp, KP_NAMES, np.array([1, 2]), np.array([1.0, -1.0], np.float32), (0.0, 2.2), tmp_cfg
    )
    assert out["body_usable"].to_list() == [True, False]


def test_facing_falls_back_to_the_shoulders(tmp_cfg):
    kp = bodies_at([(10.0, 1.0)])
    kp[0, [KPI["lHip"], KPI["rHip"]]] = np.nan
    facing = feat.facing_vectors(kp, KP_NAMES)
    assert np.isfinite(facing).all()


def test_interpolate_pose_blends_and_keeps_gaps():
    a = np.zeros((1, 3, 3), dtype=np.float32)
    b = np.ones((1, 3, 3), dtype=np.float32)
    b[0, 2] = np.nan
    mid = feat.interpolate_pose(a, b, 0.25)
    assert np.allclose(mid[0, 0], 0.25)
    assert np.isnan(mid[0, 2]).all()  # missing at either end stays missing


def test_slot_order_independent_of_width(tmp_cfg):
    """Perturbing every body must not move a single defender between slots."""
    positions = [(6.0, 2.5), (10.0, 0.8), (14.0, -1.6), (5.0, 4.0)]
    lf = lane_rows(tmp_cfg, positions)
    base = select_slots(lf, k=3)["player_id"].to_list()

    rng = np.random.default_rng(0)
    for _ in range(5):
        widened = lf.with_columns(
            pl.Series("width_union_m", rng.uniform(0.2, 2.0, lf.height).astype(np.float32))
        )
        assert select_slots(widened, k=3)["player_id"].to_list() == base


def test_baseline_columns_have_no_pose_dependency(tmp_cfg):
    """Recomputing the lane features with the pose wiped out changes nothing."""
    positions = [(6.0, 2.5), (10.0, 0.8)]
    lf = lane_rows(tmp_cfg, positions)
    kp = bodies_at(positions)
    with_body = lf.join(
        feat.body_features(
            LANE,
            kp,
            KP_NAMES,
            lf["player_id"].to_numpy(),
            lf["side"].to_numpy(),
            (0.0, 2.2),
            tmp_cfg,
        ),  # fmt: skip
        on="player_id",
    )
    without_body = lf.join(
        feat.body_features(
            LANE,
            np.full_like(kp, np.nan),
            KP_NAMES,
            lf["player_id"].to_numpy(),
            lf["side"].to_numpy(),
            (0.0, 2.2),
            tmp_cfg,
        ),  # fmt: skip
        on="player_id",
    )
    baseline = ["perp_dist_m", "along", "margin_s", "closing_mps", "side", "in_lane"]
    assert with_body.select(baseline).equals(without_body.select(baseline))
    assert without_body["width_union_m"].null_count() == without_body.height


def test_gaps_use_the_configured_fixed_width(make_cfg):
    cfg = make_cfg({"passblock.fixed_shadow_width_m": 0.8})
    df = pl.DataFrame(
        {
            "perp_dist_m": pl.Series([1.0], dtype=pl.Float32),
            "width_union_m": pl.Series([0.6], dtype=pl.Float32),
        }
    ).with_columns(feat.gaps(cfg))
    assert df["gap_base_m"][0] == pytest.approx(0.6)  # 1.0 - 0.8/2
    assert df["gap_body_m"][0] == pytest.approx(0.7)  # 1.0 - 0.6/2


def _model_inputs(tmp_cfg, positions, body_usable=None):
    lf = lane_rows(tmp_cfg, positions)
    slots = select_slots(lf, k=3)
    if body_usable is None:
        body_usable = [not p for p in slots["padded"].to_list()]
    per_def = (
        slots.join(lf.drop("along", "perp_dist_m", "side"), on="player_id", how="left")
        .with_columns(
            pl.lit(0.5, dtype=pl.Float32).alias("width_union_m"),
            pl.lit(1.0, dtype=pl.Float32).alias("cos_phi"),
            pl.lit(0.0, dtype=pl.Float32).alias("sin_phi"),
            pl.Series("body_usable", list(body_usable)),
            pl.lit(1, dtype=pl.Int32).alias("match_id"),
            pl.lit("p1").alias("pass_id"),
        )
        .with_columns(feat.gaps(tmp_cfg))
    )
    passes = pl.DataFrame(
        {
            "match_id": pl.Series([1], dtype=pl.Int32),
            "pass_id": ["p1"],
            "possession_id": pl.Series([0], dtype=pl.Int32),
            "completed": pl.Series([1], dtype=pl.Int8),
        }
    )
    return passes, per_def


def test_assemble_model_table_slots_and_flags(tmp_cfg):
    passes, per_def = _model_inputs(tmp_cfg, [(6.0, 2.5), (10.0, 0.8), (14.0, -1.6)])
    wide = feat.assemble_model_table(passes, per_def, tmp_cfg)
    assert wide.height == 1
    assert wide["perp_dist_1"][0] < wide["perp_dist_2"][0] < wide["perp_dist_3"][0]
    assert wide["body_ok"][0] and wide["n_padded"][0] == 0
    for j in (1, 2, 3):
        for col in ("width_union", "cos_phi", "sin_phi", "gap_base", "gap_body"):
            assert f"{col}_{j}" in wide.columns


def test_padding_when_few_defenders(tmp_cfg):
    passes, per_def = _model_inputs(tmp_cfg, [(10.0, 0.8)])
    wide = feat.assemble_model_table(passes, per_def, tmp_cfg)
    assert wide["n_padded"][0] == 2
    assert wide["perp_dist_2"][0] == pytest.approx(30.0)
    assert wide["body_ok"][0]  # nothing to measure in an empty slot: the body cannot change it
    assert not wide["body_ok_strict"][0]  # ... but the strict set wants k real bodies


def test_body_ok_requires_every_slot(tmp_cfg):
    passes, per_def = _model_inputs(
        tmp_cfg, [(6.0, 2.5), (10.0, 0.8), (14.0, -1.6)], body_usable=(True, False, True)
    )
    wide = feat.assemble_model_table(passes, per_def, tmp_cfg)
    assert not wide["body_ok"][0]
