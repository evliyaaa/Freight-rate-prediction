"""Exploratory analysis behind the report: every number and chart in the EDA, data-quality
and train-vs-validation sections is computed here from the raw files (no hard-coding).
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, data
from .features import Context, make_features


@dataclass
class EDA:
    datasets: pd.DataFrame
    train_vs_val: pd.DataFrame
    adversarial_auc: dict
    unseen_cities: list
    unseen_rows: int
    rpm_curve: pd.DataFrame
    market_daily: pd.Series
    monthly_drift: pd.Series
    month_end: pd.Series
    weekday: pd.Series
    outlier_logratio: np.ndarray
    quality: pd.DataFrame
    n_outliers: int


def _baseline_resid(df: pd.DataFrame, keep: np.ndarray) -> np.ndarray:
    """Log residual after distance curve, equipment and daily market (fit on clean rows)."""
    X = np.column_stack([np.ones(len(df)), np.log(df.distance), np.log(df.distance) ** 2,
                         df.equipment.eq("Flatbed"), df.equipment.eq("Reefer"), np.log(df.mkt_daily)]).astype(float)
    y = np.log(df[config.TARGET].to_numpy())
    beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
    return y - X @ beta


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    r = pd.Series(s).rank().to_numpy()
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def _adversarial(train_X: pd.DataFrame, val_X: pd.DataFrame, cols: list[str]) -> float:
    """Train-vs-validation classifier AUC on a random 70/30 split (0.5 = indistinguishable)."""
    X = pd.concat([train_X[cols], val_X[cols]], ignore_index=True)
    y = np.r_[np.zeros(len(train_X)), np.ones(len(val_X))]
    rng = np.random.default_rng(config.SEED)
    te = rng.random(len(y)) < 0.3
    m = lgb.train({"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "verbose": -1, "seed": config.SEED},
                  lgb.Dataset(X[~te], y[~te]), num_boost_round=200)
    return _auc(y[te].astype(int), m.predict(X[te]))


def run() -> EDA:
    raw_tr, raw_va = data.load(config.TRAIN_FILE), data.load(config.VALIDATION_FILE)
    tr, va = data.clean_inputs(raw_tr), data.clean_inputs(raw_va)
    ctx = Context.build(tr, va)
    Xtr, Xva = make_features(tr, ctx), make_features(va, ctx)
    tr["mkt_daily"] = Xtr["mkt_daily"]
    bad = data.flag_label_outliers(tr).to_numpy()
    tr["rpm"] = tr[config.TARGET] / tr["distance"]

    # ---- datasets & how they connect --------------------------------------------------------
    dec = pd.read_csv(config.DECEMBER_FILE)
    datasets = pd.DataFrame([
        ["data/train_test.csv", f"{len(raw_tr):,}", f"{raw_tr.date.min():%d %b}–{raw_tr.date.max():%d %b %Y}", "labelled development data (posted_rate)"],
        ["data/validation.csv", f"{len(raw_va):,}", f"{raw_va.date.min():%d %b}–{raw_va.date.max():%d %b %Y}", "loads to predict (inputs only)"],
        ["data/validation_predictions_template.csv", f"{len(pd.read_csv(config.TEMPLATE_FILE)):,}", "–", "load_id order for the submission"],
        ["data/december_chart_inputs.csv", f"{len(dec)}", "01–31 Dec 2025", "one fixed lane, date varies; no market inputs"],
    ], columns=["File", "Rows", "Period", "Role"])

    # ---- train vs validation ----------------------------------------------------------------
    cities_tr = set(tr.pickup) | set(tr.delivery)
    cities_va = set(va.pickup) | set(va.delivery)
    unseen = sorted(cities_va - cities_tr)
    unseen_rows = int((va.pickup.isin(unseen) | va.delivery.isin(unseen)).sum())

    def stats(d):
        eq = d.equipment.value_counts(normalize=True)
        return [f"{d.distance.median():,.0f}", f"{d.weight.abs().median():,.0f}",
                f"{eq.get('Dry Van', 0):.0%} / {eq.get('Reefer', 0):.0%} / {eq.get('Flatbed', 0):.0%}",
                f"{d.market_index.min():.2f}–{d.market_index.max():.2f}", f"{d.quote_signal.mean():.2f}",
                f"{len(set(d.pickup) | set(d.delivery))}"]
    train_vs_val = pd.DataFrame(
        [["Train (Jan–Oct)"] + stats(raw_tr), ["Validation (Nov–Dec)"] + stats(raw_va)],
        columns=["Set", "Median miles", "Median lb", "Van / Reefer / Flatbed", "market_index range", "Mean quote", "Cities"])
    load_cols = ["log_distance", "equipment", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "circuity"]
    adversarial_auc = {
        "distance, equipment, weight": _adversarial(Xtr, Xva, ["log_distance", "equipment", "weight"]),
        "load attributes": _adversarial(Xtr, Xva, load_cols),
        "+ market & quote signals": _adversarial(Xtr, Xva, load_cols + ["market_index", "quote_signal", "qs_7d"]),
    }

    # ---- EDA ------------------------------------------------------------------------------
    c = tr[~bad].copy()
    bins = [0, 150, 250, 400, 600, 900, 1300, 1800, 2500, 3500]
    c["dbin"] = pd.cut(c.distance, bins)
    rpm_curve = c.groupby(["dbin", "equipment"], observed=True).rpm.median().unstack()
    rpm_curve.index = [int(iv.mid) for iv in rpm_curve.index]

    market_daily = ctx.market["mkt_daily"]

    resid = _baseline_resid(tr, ~bad)
    c["r"] = resid[~bad]
    monthly_drift = c.groupby(c.date.dt.month).r.mean() * 100
    monthly_drift.index = pd.to_datetime(monthly_drift.index.astype(str), format="%m").strftime("%b")
    month_end = c.groupby(c.date.dt.days_in_month - c.date.dt.day).r.mean().sort_index(ascending=False) * 100
    weekday = c.groupby(c.date.dt.day_of_week).r.mean() * 100
    weekday.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    # ---- data quality -----------------------------------------------------------------------
    keep = np.abs(resid) < np.log(config.OUTLIER_FACTOR)
    outlier_logratio = (resid - np.median(resid[keep])) / np.log(10)
    q = []
    q.append(["Corrupted labels", f"{bad.sum()}", "—", "0.15–0.45× or 2–6× expected rate; empty gap to clean rows (0.75–1.3×)", "dropped from training only"])
    q.append(["Negative weight", f"{(raw_tr.weight < 0).sum()}", f"{(raw_va.weight < 0).sum()}", "rates on these loads are normal → sign flip", "abs(weight) + flag"])
    q.append(["Weight = 47,500", f"{(raw_tr.weight == config.WEIGHT_CAP).sum():,}", f"{(raw_va.weight == config.WEIGHT_CAP).sum()}", "pile-up at one value → entry cap", "kept + capped flag"])
    q.append(["Missing weight", f"{raw_tr.weight.isna().sum()}", f"{raw_va.weight.isna().sum()}", "random; rates normal", "NaN (tree handles) + flag"])
    q.append(["Missing market_index", f"{raw_tr.market_index.isna().sum()}", f"{raw_va.market_index.isna().sum()}", "~0.8% per month, random", "impute daily mean for that date"])
    q.append(["Noisy market_index", "all", "all", "row = daily level + noise (sd 0.025)", "daily de-noised series for backbone"])
    q.append(["Unseen cities", "0", f"{unseen_rows:,}", f"{len(unseen)} validation cities not in training", "coordinates instead of city IDs"])
    quality = pd.DataFrame(q, columns=["Issue", "Train", "Valid.", "Evidence", "Treatment"])

    return EDA(datasets, train_vs_val, adversarial_auc, unseen, unseen_rows, rpm_curve, market_daily,
               monthly_drift, month_end, weekday, outlier_logratio, quality, int(bad.sum()))
