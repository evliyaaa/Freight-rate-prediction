"""Loading and cleaning. Every fix here is driven by a finding from EDA (see docs/adr)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def clean_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Repair input columns. Safe for train, validation and chart inputs alike."""
    df = df.copy()
    if "weight" in df:
        # Negative weights are sign-flip entry errors: their rates match the positive
        # population, so |weight| restores the true value.
        df["weight_was_negative"] = (df["weight"] < 0).astype("int8")
        df["weight"] = df["weight"].abs()
        df["weight_is_capped"] = (df["weight"] >= config.WEIGHT_CAP).astype("int8")
        # Missing weights stay NaN: gradient boosting learns the best split direction.
        df["weight_is_missing"] = df["weight"].isna().astype("int8")
    return df


def _robust_baseline(df: pd.DataFrame) -> np.ndarray:
    """Log-linear rate model (distance curve x equipment x daily market), fit with
    two rounds of trimming so the corrupted labels cannot pull the fit."""
    X = np.column_stack(
        [
            np.ones(len(df)),
            np.log(df["distance"]),
            df["equipment"].eq("Flatbed"),
            df["equipment"].eq("Reefer"),
            np.log(df["mkt_daily"]),
        ]
    ).astype(float)
    y = np.log(df[config.TARGET].to_numpy())
    keep = np.ones(len(df), dtype=bool)
    for _ in range(3):
        beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        resid = y - X @ beta
        keep = np.abs(resid) < np.log(config.OUTLIER_FACTOR)
    return resid


def flag_label_outliers(df: pd.DataFrame) -> pd.Series:
    """True for rows whose posted_rate is a corrupted label (training only).
    Requires the `mkt_daily` feature (see features.add_market_features)."""
    resid = _robust_baseline(df)
    return pd.Series(np.abs(resid) >= np.log(config.OUTLIER_FACTOR), index=df.index)
