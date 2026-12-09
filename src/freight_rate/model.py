"""Model: LightGBM linear-tree + CatBoost ensemble on log rate-per-mile.

Why log rate-per-mile:
* rates are multiplicative (distance x per-mile price x market level), so log space
  turns them into additive effects that trees split on cleanly;
* dividing by distance removes ~95% of raw variance, leaving the trees the economically
  interesting part (per-mile price), and errors become relative (%), matching how
  brokers think about rate accuracy.

Hybrid structure: log_rpm = trend_slope * t_months + GBM(features)
* Rates creep up ~0.6%/month beyond what the market index explains. Trees cannot
  extrapolate a time trend (they would predict Nov-Dec at the historical average level,
  a -1.8% bias in backtests), so the slope is estimated by a multivariate OLS that
  controls for distance, equipment, market level, quote signal and month-end, then
  removed from the target before boosting and added back at prediction time.

Ensemble members (averaged in log space, each over several seeds):
* `huber`  - standard leaf-wise GBDT with a Huber loss (robust to residual label noise);
* `linear` - GBDT with linear models in the leaves: extrapolates smoothly along the
             market / distance axes where piecewise-constant trees go flat;
* `cat`    - CatBoost: symmetric (oblivious) trees + ordered boosting, a structurally
             different learner whose errors correlate less with LightGBM's.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

try:  # optional member
    from catboost import CatBoostRegressor
except ImportError:  # pragma: no cover
    CatBoostRegressor = None

from . import config
from .features import TREND_COL

_BASE = dict(
    learning_rate=0.03,
    num_boost_round=1500,
    num_leaves=31,
    min_data_in_leaf=40,
    bagging_fraction=0.8,
    bagging_freq=1,
    feature_fraction=0.8,
    lambda_l2=1.0,
    verbose=-1,
)

MEMBERS: dict[str, dict] = {
    "huber": {**_BASE, "objective": "huber", "alpha": 0.15},
    "linear": {**_BASE, "objective": "regression", "linear_tree": True, "linear_lambda": 1.0, "num_boost_round": 800},
    "cat": {
        "engine": "catboost",
        "loss_function": "RMSE",
        "iterations": 2000,
        "learning_rate": 0.06,
        "depth": 8,
        "l2_leaf_reg": 3.0,
        "verbose": False,
        "allow_writing_files": False,
        "thread_count": -1,
    },
}
CAT_FEATURES = ["equipment"]

# Shipped ensemble, chosen by `python -m freight_rate.compare` (report section 6, ADR-0003):
# best mean MAPE of all 15 member blends, significant vs the previous huber+linear ensemble
# (paired bootstrap), and no regression on the Sep-Oct fold or unseen cities.
DEFAULT_MEMBERS: tuple[str, ...] = ("linear", "cat")


def _cat_frame(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CAT_FEATURES:
        if c in X:
            X[c] = X[c].astype(str)
    return X


def _backbone_design(X: pd.DataFrame) -> np.ndarray:
    """Log-linear pricing backbone: distance curve x equipment x market x time trend."""
    eq = X["equipment"].astype(str)
    ld = X["log_distance"]
    return np.column_stack(
        [
            np.ones(len(X)),
            ld,
            ld**2,
            eq.eq("Flatbed"),
            eq.eq("Reefer"),
            eq.eq("Flatbed") * ld,
            eq.eq("Reefer") * ld,
            np.log(X["mkt_daily"]),
            np.log(X["mkt_28d"]),
            X["qs_7d"],
            X["days_to_month_end"],
            X[TREND_COL],  # must stay last: its coefficient is the trend slope
        ]
    ).astype(float)


class Backbone:
    """Weighted least squares on the backbone design. `mode`:
    * "trend": only the time-trend term is used as offset (trees learn the rest)
    * "full":  the whole linear prediction is the offset (trees learn the residual)
    * "none":  no offset."""

    def __init__(self, mode: str = "trend"):
        self.mode, self.beta = mode, None

    def fit(self, X, y, weight=None):
        if self.mode == "none":
            return self
        A = _backbone_design(X)
        sw = np.sqrt(np.ones(len(y)) if weight is None else weight)[:, None]
        self.beta, *_ = np.linalg.lstsq(A * sw, y * sw[:, 0], rcond=None)
        return self

    @property
    def slope(self) -> float:
        return 0.0 if self.beta is None else float(self.beta[-1])

    def offset(self, X) -> np.ndarray:
        if self.mode == "none":
            return np.zeros(len(X))
        if self.mode == "trend":
            return self.slope * X[TREND_COL].to_numpy()
        return _backbone_design(X) @ self.beta


def to_target(rate: pd.Series, distance: pd.Series) -> np.ndarray:
    return np.log(np.asarray(rate, dtype=float) / np.asarray(distance, dtype=float))


def from_target(pred: np.ndarray, distance: pd.Series) -> np.ndarray:
    return np.exp(pred) * np.asarray(distance, dtype=float)


@dataclass
class RateModel:
    features: list[str]
    members: tuple[str, ...] = DEFAULT_MEMBERS
    backbone: str = "trend"
    seeds: tuple[int, ...] = (config.SEED,)
    params: dict[str, dict] = field(default_factory=lambda: {k: dict(v) for k, v in MEMBERS.items()})
    models_: list = field(default_factory=list, init=False)
    backbone_: Backbone | None = field(default=None, init=False)

    @property
    def slope_(self) -> float:
        return self.backbone_.slope

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "RateModel":
        self.backbone_ = Backbone(self.backbone).fit(X, y, sample_weight)
        y = y - self.backbone_.offset(X)
        X = X[self.features]
        self.models_ = []
        for name in self.members:
            for seed in self.seeds:
                params = dict(self.params[name])
                if params.pop("engine", "lightgbm") == "catboost":
                    if CatBoostRegressor is None:
                        raise ImportError("catboost is not installed: pip install catboost")
                    cats = [c for c in CAT_FEATURES if c in self.features]
                    m = CatBoostRegressor(**params, random_seed=seed, cat_features=cats)
                    # Centre the target: CatBoost only boosts from the average for some
                    # losses. Starting Huber at 0 puts every residual outside delta, where
                    # its Hessian is 0 and Newton leaf steps explode (seen in backtest).
                    m.center_ = float(np.average(y, weights=sample_weight))
                    m.fit(_cat_frame(X), y - m.center_, sample_weight=sample_weight)
                else:
                    params["seed"] = seed
                    rounds = params.pop("num_boost_round")
                    ds = lgb.Dataset(X, label=y, weight=sample_weight, free_raw_data=False)
                    m = lgb.train(params, ds, num_boost_round=rounds)
                self.models_.append((name, m))
        return self

    def predict(self, X: pd.DataFrame, by_member: bool = False):
        offset = self.backbone_.offset(X)
        X = X[self.features]
        per = {}
        for name, m in self.models_:
            if self._is_cat(name):
                per.setdefault(name, []).append(m.predict(_cat_frame(X)) + m.center_)
            else:
                per.setdefault(name, []).append(m.predict(X))
        per = {k: np.mean(v, axis=0) + offset for k, v in per.items()}
        return per if by_member else np.mean(list(per.values()), axis=0)

    def _is_cat(self, name: str) -> bool:
        return self.params[name].get("engine") == "catboost"

    def feature_importance(self) -> pd.Series:
        """Normalised importance per member family (LightGBM gain / CatBoost
        PredictionValuesChange), averaged with equal weight per model."""
        imps = []
        for name, m in self.models_:
            raw = m.get_feature_importance() if self._is_cat(name) else m.feature_importance("gain")
            s = pd.Series(np.asarray(raw, dtype=float), index=self.features)
            imps.append(s / s.sum())
        return pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False)
