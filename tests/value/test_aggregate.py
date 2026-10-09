"""Phase 5b: per-90 units, exposure accounting, ranking gate."""

import polars as pl
import pytest

from bodyshadow.metrics.aggregate import per90


def exposure_row(pid, usable_s, def_per90=1500.0):
    return {
        "match_id": 1, "player_id": pid, "team_id": 9, "position_group": "X",
        "on_pitch_min": 90.0, "usable_defensive_s": usable_s, "radius_defensive_s": usable_s * 1.5,
        "covered_share": 1 / 1.5, "defensive_s_per90": def_per90,
    }  # fmt: skip


def dv_rows(pid, values, culled=None):
    n = len(values)
    culled = culled or [False] * n
    return pl.DataFrame(
        {
            "match_id": [1] * n, "frame": [2 * i for i in range(n)], "player_id": [pid] * n,
            "base": [0.1] * n, "V_meas": [0.05] * n, "V_cf": [0.05] * n, "dV": values,
            "dV_size": [v / 2 for v in values], "dV_posture": [v / 2 for v in values],
            "dOmega_q": values, "dOmega_sr": values, "culled": culled,
            "keeper_found": [True] * n,
        }
    )  # fmt: skip


def test_per90_units_and_exposure(tmp_cfg):
    # 600 shooting-zone frames at 5 Hz = 120 s, each dV = 0.01 -> sum dV dt = 1.2 threat-seconds;
    # 1200 usable defensive seconds, 1500 defensive seconds per 90 -> 1.2 / 1200 * 1500 = 1.5
    exp = pl.DataFrame([exposure_row(7, 1200.0)])
    out = per90(dv_rows(7, [0.01] * 600).lazy(), exp, tmp_cfg)
    row = out.row(0, named=True)
    assert row["shooting_zone_s"] == pytest.approx(120.0)
    assert row["xgppos_per90"] == pytest.approx(1.5, rel=1e-5)
    assert row["xgppos_size_per90"] + row["xgppos_posture_per90"] == pytest.approx(1.5, rel=1e-5)
    assert row["ranked"] and row["rank"] == 1


def test_culled_frames_count_as_exposure(tmp_cfg):
    """Adding culled frames (dV = 0) raises shooting exposure and leaves the per-90 unchanged —
    the per-90 denominator is all usable defensive time, culled or not."""
    exp = pl.DataFrame([exposure_row(7, 1200.0)])
    plain = per90(dv_rows(7, [0.01] * 600).lazy(), exp, tmp_cfg).row(0, named=True)
    more = dv_rows(7, [0.01] * 600 + [0.0] * 100, culled=[False] * 600 + [True] * 100)
    with_culled = per90(more.lazy(), exp, tmp_cfg).row(0, named=True)
    assert with_culled["shooting_zone_s"] == pytest.approx(140.0)
    assert with_culled["xgppos_per90"] == pytest.approx(plain["xgppos_per90"], rel=1e-6)


def test_below_threshold_listed_not_ranked(tmp_cfg):
    exp = pl.DataFrame([exposure_row(1, 900.0), exposure_row(2, 900.0), exposure_row(3, 900.0)])
    dv = pl.concat([dv_rows(1, [0.02] * 700), dv_rows(2, [0.01] * 650), dv_rows(3, [0.5] * 100)])
    out = per90(dv.lazy(), exp, tmp_cfg).sort("player_id")
    assert out["ranked"].to_list() == [True, True, False]  # 3 has 20 s < 120 s
    assert out["rank"].to_list() == [1, 2, None]


def test_defender_without_shooting_frames_has_zero(tmp_cfg):
    exp = pl.DataFrame([exposure_row(1, 900.0), exposure_row(5, 400.0)])
    out = per90(dv_rows(1, [0.01] * 10).lazy(), exp, tmp_cfg).sort("player_id")
    assert out.height == 2
    assert out["xgppos_per90"][1] == 0.0 and not out["ranked"][1]


def test_contact_frames_leave_sum_not_exposure(tmp_cfg):
    exp = pl.DataFrame([exposure_row(7, 1200.0)])
    dv = dv_rows(7, [0.01] * 600).with_columns(
        pl.when(pl.col("frame") == 0).then(None).otherwise(pl.col("dV")).alias("dV")
    )
    row = per90(dv.lazy(), exp, tmp_cfg).row(0, named=True)
    assert row["shooting_zone_s"] == pytest.approx(120.0)
    assert row["xgppos_per90"] == pytest.approx(1.5 * 599 / 600, rel=1e-5)
