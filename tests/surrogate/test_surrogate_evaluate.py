import numpy as np
import polars as pl
import pytest
from surrogate_synth import make_table, with_target

from bodyshadow.metrics import scoring
from bodyshadow.surrogate import evaluate as E
from bodyshadow.surrogate.model import HurdleXGB, PlainXGB, xgb_params

FAST = {"surrogate.xgb.n_estimators": 60, "surrogate.bootstrap_reps": 200}


def test_hurdle_predicts_zero_for_culled_like_rows(make_cfg):
    cfg = make_cfg()  # the pre-registered settings: small data, fast enough
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (2000, 3)).astype(np.float32)
    y = np.where(X[:, 0] > 0.7, 0.2 + 0.5 * X[:, 1], 0.0).astype(np.float32)  # culled below 0.7
    m = HurdleXGB(xgb_params(cfg)).fit(X, y)
    culled = X[:, 0] < 0.5
    assert np.abs(m.predict(X[culled])).max() < 0.02
    assert m.predict_nonzero(X[culled]).max() < 0.1
    assert np.corrcoef(m.predict(X[~culled]), y[~culled])[0, 1] > 0.9


def test_hurdle_output_in_range(make_cfg):
    cfg = make_cfg()  # the pre-registered settings: small data, fast enough
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, (1500, 2)).astype(np.float32)
    y = np.where(X[:, 0] > 0.5, X[:, 1], 0.0).astype(np.float32)
    p = HurdleXGB(xgb_params(cfg)).fit(X, y).predict(X)
    assert p.min() >= -0.05 and p.max() <= 1.05
    assert np.isfinite(p).all()
    # nothing to learn: all-zero or no positives falls back to constants, never crashes
    assert np.all(HurdleXGB(xgb_params(cfg)).fit(X, np.zeros(1500, np.float32)).predict(X) == 0)
    assert PlainXGB(xgb_params(cfg)).fit(X, y).predict(X).shape == (1500,)


def test_lomo_folds_equal_match_count(make_cfg):
    cfg = make_cfg(FAST)
    t = with_target(make_table(200), np.zeros(400))
    folds = E.make_folds(t, "lomo", cfg)
    assert len(folds) == t["match_id"].n_unique() == 2
    for _, te in folds:
        assert t[te]["match_id"].n_unique() == 1


def test_no_random_split_available(make_cfg):
    cfg = make_cfg(FAST)
    t = with_target(make_table(200), np.zeros(400))
    for bad in ("random", "kfold", "shuffle"):
        with pytest.raises(ValueError, match="no random split"):
            E.make_folds(t, bad, cfg)
    assert E.PROTOCOLS == ("lomo", "player_kfold")


def test_baselines_use_same_rows_as_model(make_cfg):
    cfg = make_cfg(FAST)
    t = make_table(300)
    t = with_target(t, (t["heading_ball_cos"].to_numpy() + 1) / 4)
    t = t.with_columns(  # a few null widths: width rows are a subset, baselines follow them
        pl.when(pl.int_range(pl.len()) % 7 == 0).then(None).otherwise(pl.col("projected_width_m"))
        .alias("projected_width_m")
    )  # fmt: skip
    oof = E.run_cv(t, "width", "player_kfold", cfg)
    assert oof.height == t["projected_width_m"].is_not_null().sum()
    for m in E.MODELS:
        assert oof[m].is_not_null().all() and not oof[m].is_nan().any()
    assert (oof["fold"] >= 0).all()


def test_planted_signal_recovered(make_cfg):
    cfg = make_cfg(FAST)
    t = make_table()
    rng = np.random.default_rng(3)
    on = t["in_goal_cone"].to_numpy()
    # Ω depends on heading and speed, not on the distance to the ball
    omega = on * (
        0.1 + 0.3 * (t["heading_ball_cos"].to_numpy() + 1) / 2 * t["speed"].to_numpy() / 10
    )
    t = with_target(t, omega + on * rng.normal(0, 0.01, t.height))
    oof = E.run_cv(t, "omega", "lomo", cfg)
    d = E.fold_deltas(oof)
    assert (d["vs_b1"] > 0.3).all()  # both folds, by a wide margin


def test_no_lift_when_only_distance_matters(make_cfg):
    cfg = make_cfg(FAST)
    t = make_table()
    rng = np.random.default_rng(4)
    omega = 0.05 * t["dist_ball"].to_numpy() + rng.normal(0, 0.02, t.height)
    t = with_target(t, omega)
    oof = E.run_cv(t, "width", "lomo", cfg)  # width = 0.5 + omega: no hurdle, pure regression
    d = E.fold_deltas(oof)
    assert (d["vs_b1"].abs() < 0.05).all()


def test_bootstrap_matches_the_phase4_scheme(make_cfg):
    """The cluster-sum bootstrap gives the same interval as scoring.cluster_bootstrap_delta."""
    cfg = make_cfg({"surrogate.bootstrap_reps": 400})
    rng = np.random.default_rng(5)
    n = 3000
    y = rng.normal(0, 1, n)
    oof = pl.DataFrame(
        {
            "match_id": np.repeat([1, 2], n // 2),
            "possession_id": np.arange(n) // 20,
            "y": y,
            "surrogate": y + rng.normal(0, 0.6, n),
            "b1": y + rng.normal(0, 0.9, n),
            "b2": rng.normal(0, 1, n),
        }
    )
    ours = E.bootstrap_r2_deltas(oof, cfg).row(0, named=True)
    point, lo, hi = scoring.cluster_bootstrap_delta(
        oof, E.r2, "possession_id", "match_id", 400, 13, y_col="y", a_col="b1", b_col="surrogate"
    )
    assert ours["delta_r2"] == pytest.approx(point)
    assert ours["lo"] == pytest.approx(lo, abs=0.02) and ours["hi"] == pytest.approx(hi, abs=0.02)


def test_decompose_and_metric_table(make_cfg):
    cfg = make_cfg(FAST)
    t = make_table(300)
    t = with_target(t, (t["heading_ball_cos"].to_numpy() + 1) / 4).with_columns(
        pl.lit("box").alias("ball_zone"), pl.lit("open_play").alias("phase_of_play")
    )
    oof = E.run_cv(t, "omega", "lomo", cfg)
    m = E.metric_table(oof)
    assert set(m["fold"]) == {-1, 0, 1}
    assert set(m["model"]) >= set(E.MODELS)
    dec = E.decompose_errors(oof, t, sd=float(t["omega"].std()))
    assert set(dec["factor"]) == set(E.DECOMPOSE_BY)
    assert dec.filter(pl.col("factor") == "held-out match")["n"].sum() == oof.height
