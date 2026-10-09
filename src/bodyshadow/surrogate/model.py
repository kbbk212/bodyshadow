"""The surrogate's estimators (phase 6b): XGBoost with the pre-registered settings.

Settings are fixed in `surrogate.xgb` (user decision 9 Oct, before any score;
`docs/phase6_analysis_plan.md` section 2). Nothing here tunes anything.

**Hurdle.** Ω is exactly 0 for most defender-frames (the cull proved the body blocks nothing), and
dV is exactly 0 wherever neither the measured nor the canonical body can block. One squared-error
regressor smears that spike over the positives, so the hurdle fits `P(y != 0)` with a classifier and
`E[y | y != 0]` with a regressor on the non-zero rows, and predicts their product. For Ω every
non-zero value is positive; for dV it can be either sign, and the regressor is unrestricted.
"""

from collections.abc import Mapping

import numpy as np
from xgboost import XGBClassifier, XGBRegressor

from bodyshadow.config import Config
from bodyshadow.runtime.memory import assert_available_ram


def xgb_params(cfg: Config) -> dict:
    """The fixed XGBoost settings, plus threads, seed and the RAM floor checked before each fit."""
    sc = cfg.surrogate
    params = dict(sc.xgb.to_dict())
    params.update(n_jobs=int(sc.n_threads), random_state=int(sc.seed))
    params["min_free_ram_gb"] = float(cfg.runtime.min_free_ram_gb)
    return params


def _split(params: Mapping) -> tuple[dict, float]:
    p = dict(params)
    return p, float(p.pop("min_free_ram_gb", 0.0))


class ConstantModel:
    """Predicts one number: the fallback when a hurdle part has nothing to learn from."""

    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.value, np.float32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.full(X.shape[0], self.value, np.float32)
        return np.column_stack([1 - p, p])


class PlainXGB:
    """One `XGBRegressor`, squared error."""

    def __init__(self, params: Mapping):
        self.params, self.ram = _split(params)
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlainXGB":
        assert_available_ram(self.ram, "surrogate fit")
        self.model = XGBRegressor(objective="reg:squarederror", **self.params).fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X).astype(np.float32)


class HurdleXGB:
    """`E[y] = P(y != 0) * E[y | y != 0]`; `predict_nonzero` exposes the first part (for AUC)."""

    def __init__(self, params: Mapping, min_nonzero: int = 2):
        self.params, self.ram = _split(params)
        self.min_nonzero = min_nonzero  # fewer non-zero rows than this: their mean, not a tree
        self.clf = self.reg = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HurdleXGB":
        assert_available_ram(self.ram, "surrogate hurdle fit")
        nz = y != 0
        if nz.all() or not nz.any():
            self.clf = ConstantModel(float(nz.mean()))
        else:
            self.clf = XGBClassifier(objective="binary:logistic", **self.params).fit(X, nz)
        if nz.sum() >= self.min_nonzero:
            self.reg = XGBRegressor(objective="reg:squarederror", **self.params).fit(X[nz], y[nz])
        else:
            self.reg = ConstantModel(float(y[nz].mean()) if nz.any() else 0.0)
        return self

    def predict_nonzero(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)[:, 1].astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_nonzero(X) * self.reg.predict(X)).astype(np.float32)


def make_model(hurdle: bool, cfg: Config):
    params = xgb_params(cfg)
    return HurdleXGB(params) if hurdle and bool(cfg.surrogate.hurdle) else PlainXGB(params)
