"""Validation design.

The deployment task is a *forward-in-time* forecast: train on Jan-Oct, predict Nov-Dec
(a 2-month horizon), with ~12% of target loads touching cities never seen in training.
A random K-fold split would leak future market state into the past and overstate skill,
so validation mirrors deployment exactly:

* Rolling-origin backtest, 2-month horizon each:
      fold 1: train Jan-Apr -> test May-Jun
      fold 2: train Jan-Jun -> test Jul-Aug
      fold 3: train Jan-Aug -> test Sep-Oct   (closest analogue to Nov-Dec)
* Cold-start check: in each fold, 8 cities are hidden from training and the loads
  touching them are scored separately (simulates the 8 unseen validation cities).
* Metrics are reported on clean test labels (model skill) and on all labels
  (what a scorer that keeps the corrupted labels would see).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FOLDS = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01"),
]
N_COLD_CITIES = 8


def time_folds(dates: pd.Series):
    for start, end in FOLDS:
        train_idx = np.where(dates < start)[0]
        test_idx = np.where((dates >= start) & (dates < end))[0]
        yield f"{start[:7]}..{end[:7]}", train_idx, test_idx


def cold_cities(df: pd.DataFrame, seed: int) -> set[str]:
    cities = np.array(sorted(set(df["pickup"]) | set(df["delivery"])))
    return set(np.random.default_rng(seed).choice(cities, N_COLD_CITIES, replace=False))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE%": float(np.mean(np.abs(err) / y_true) * 100),
        "MedAPE%": float(np.median(np.abs(err) / y_true) * 100),
        "Bias%": float((y_pred.sum() / y_true.sum() - 1) * 100),
    }
