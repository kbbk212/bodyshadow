import numpy as np
import polars as pl
from conftest import MATCH_ID
from surrogate_synth import make_table, with_target

from bodyshadow.io.schemas import SurrogatePred
from bodyshadow.runtime import checkpoint as ck
from bodyshadow.surrogate import apply as A
from bodyshadow.surrogate.features import match_features

FAST = {"surrogate.xgb.n_estimators": 30}


def _models(cfg):
    t = make_table(300)
    t = with_target(t, (t["heading_ball_cos"].to_numpy() + 1) / 4)
    return A.fit_final(t, cfg)


def test_apply_runs_on_tracking_only_match(pose_cfg, make_cfg):
    cfg = make_cfg({"data.pose_match_ids": [], **FAST})  # same roots: no longer a pose match
    feats = match_features(cfg, MATCH_ID)
    pred = A.predict_match(feats, _models(cfg))
    SurrogatePred.validate(pred)
    assert pred.height == feats.height
    cov = pred["usable"].to_numpy()
    assert pred.filter(~pl.Series(cov))["omega_hat"].null_count() == (~cov).sum()
    assert pred.filter(pl.Series(cov))["omega_hat"].null_count() == 0
    # dV is 0 (not null) for covered rows outside the shooting zone
    out_zone = pred.filter(pl.col("usable") & ~pl.col("in_shooting_zone"))
    assert (out_zone["dV_hat"] == 0).all()


def test_per90_same_function_as_phase5(pose_cfg, make_cfg, monkeypatch):
    cfg = make_cfg(FAST)
    feats = match_features(cfg, MATCH_ID)
    pred = A.predict_match(feats, _models(cfg))
    ck.write_chunk(pred, ck.match_path(cfg.paths.derived_root, "surrogate_pred", MATCH_ID),
                   SurrogatePred)  # fmt: skip
    calls = {"per90": 0, "exposure": []}
    real_per90, real_exp = A.aggregate.per90, A.aggregate.exposure

    def per90(*a, **k):
        calls["per90"] += 1
        return real_per90(*a, **k)

    def exposure(*a, **k):
        calls["exposure"].append(k.get("coverage"))
        return real_exp(*a, **k)

    monkeypatch.setattr(A.aggregate, "per90", per90)
    monkeypatch.setattr(A.aggregate, "exposure", exposure)
    league = A.league_per90(cfg, [MATCH_ID])
    assert calls == {"per90": 1, "exposure": ["surrogate_pred"]}
    assert league.height > 0 and "xgppos_per90" in league.columns
    assert np.isfinite(league["xgppos_per90"].fill_null(0).to_numpy()).all()
