import polars as pl
from conftest import AWAY, HOME, MATCH_ID

from scripts import validate as V


def _hab(rows):
    return pl.DataFrame(
        rows, schema=["match_id", "player_id", "team_id", "covered_s", "W", "F", "S"], orient="row"
    )


def test_top_ranked_respects_thresholds(make_cfg):
    cfg = make_cfg({"validation.top_n": 2, "validation.bootstrap_reps": 50})
    hab = _hab(
        [
            (1, 10, 5, 900.0, 0.9, 0.5, 2.0),  # one qualifying match only -> never listed
            (2, 10, 5, 100.0, 0.95, 0.5, 2.0),  # below the per-match threshold
            (1, 11, 5, 900.0, 0.7, 0.5, 2.0),
            (2, 11, 5, 900.0, 0.7, 0.5, 2.0),
            (1, 12, 6, 900.0, 0.6, 0.5, 3.0),
            (2, 12, 6, 900.0, 0.9, 0.5, 3.0),
            (1, 13, 6, 900.0, 0.5, 0.5, 1.0),
            (2, 13, 6, 900.0, 0.5, 0.5, 1.0),
        ]
    )
    means = V.player_means(hab, float(cfg.validation.min_exposure_per_match_s))
    pos = means.with_columns(pl.lit("Central Defender").alias("position_group"))
    top = V.face_validity(cfg, hab, pos)
    assert top["player_id"].to_list() == [12, 11]  # 10 has 1 qualifying match; 13 is narrower
    assert (top["matches"] >= 2).all()
    assert (top["W_lo"] <= top["W"]).all() and (top["W"] <= top["W_hi"]).all()


def test_shots_conceded_counts_opponent_shots_only(pose_cfg):
    """The fixture's only shot is taken by the away team: it is conceded by home, not by away."""
    hab = _hab([(MATCH_ID, 102, HOME, 900.0, 0.6, 0.5, 2.0), (MATCH_ID, 202, AWAY, 900.0, 0.6,
                                                               0.5, 2.0)])  # fmt: skip
    m2 = pl.DataFrame(
        {"match_id": [MATCH_ID] * 2, "player_id": [102, 202], "team_id": [HOME, AWAY],
         "M2": [0.0, 0.0], "usable_defensive_s": [900.0] * 2, "sum_dV_s": [0.0, 0.0]}
    )  # fmt: skip
    cfg = pose_cfg
    t = V.team_level_table(cfg, hab, m2)
    shots = dict(zip(t["team_id"].to_list(), t["shots"].to_list(), strict=True))
    assert shots.get(HOME, 0) == 1
    assert shots.get(AWAY, 0) == 0
