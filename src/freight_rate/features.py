"""Feature engineering.

Feature families (tree features):
1. Load physics: distance, equipment, weight (+ data-quality flags).
2. Geography: coordinates instead of city IDs, so the 8 cities that appear only in
   validation are placed next to their geographic neighbours; plus freight-network
   balance (outbound vs. inbound volume: head-haul vs. back-haul markets).
3. Market state: row-level market_index and quote_signal, plus a 7-day smoothed daily
   quote signal (the market-wide quoting level).
4. Calendar: weekday and days-to-month-end (month-end freight push).

Deliberately NOT tree features (backtests showed they hurt, see ADR-0003):
* rolling market levels/momentum/volume: together they fingerprint each date, letting
  trees memorise day-specific noise that does not carry forward in time;
* calendar month / time index: never extrapolate to Nov-Dec. Time enters only through
  the parametric trend in model.py.

Context tables are built from *input columns only* (never posted_rate), so building
them from validation rows as well leaks no labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_MI = 3958.8
TREND_COL = "t_months"
TIME_ORIGIN = pd.Timestamp("2025-01-01")
# Columns produced for the backbone / outlier filter but kept out of the trees.
NON_TREE = {TREND_COL, "mkt_daily", "mkt_28d"}


def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


class Context:
    """Label-free lookup tables learned from all known feature rows."""

    def __init__(self, market: pd.DataFrame, city_balance: pd.DataFrame, city_coords: pd.DataFrame):
        self.market, self.city_balance, self.city_coords = market, city_balance, city_coords

    @classmethod
    def build(cls, *frames: pd.DataFrame) -> "Context":
        rows = pd.concat(frames, ignore_index=True)

        # Daily market calendar: per-row market_index = daily level + noise (sd 0.025),
        # averaging ~160 loads/day recovers the level almost exactly.
        daily = rows.groupby("date").agg(mkt_daily=("market_index", "mean"), qs_daily=("quote_signal", "mean"))
        daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"))
        daily = daily.interpolate(limit_direction="both")
        daily["mkt_28d"] = daily["mkt_daily"].rolling(28, min_periods=1).mean()
        daily["qs_7d"] = daily["qs_daily"].rolling(7, min_periods=1).mean()

        out_ = rows.groupby("pickup").size().rename("outbound")
        in_ = rows.groupby("delivery").size().rename("inbound")
        bal = pd.concat([out_, in_], axis=1).fillna(0)
        bal["balance"] = np.log((bal["outbound"] + 1) / (bal["inbound"] + 1))
        bal["share"] = (bal["outbound"] + bal["inbound"]) / (2 * len(rows))

        coords = pd.concat(
            [
                rows[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
                rows[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
            ]
        ).drop_duplicates("city").set_index("city")
        return cls(daily, bal, coords)


def make_features(df: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    df = df.copy()
    # Chart inputs carry city names only: restore coordinates from the city table.
    for side in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            if f"{side}_{axis}" not in df:
                df[f"{side}_{axis}"] = df[side].map(ctx.city_coords[axis])

    f = pd.DataFrame(index=df.index)
    # 1. load physics
    f["log_distance"] = np.log(df["distance"])
    f["equipment"] = pd.Categorical(df["equipment"], categories=["Dry Van", "Flatbed", "Reefer"])
    f["weight"] = df["weight"]
    for flag in ("weight_is_capped", "weight_is_missing", "weight_was_negative"):
        f[flag] = df[flag] if flag in df else 0

    # 2. geography
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        f[col] = df[col]
    crow = _haversine(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    f["circuity"] = df["distance"] / np.maximum(crow, 1.0)
    f["d_lat"] = df["delivery_lat"] - df["pickup_lat"]
    f["d_lon"] = df["delivery_lon"] - df["pickup_lon"]
    bal = ctx.city_balance
    for side in ("pickup", "delivery"):
        f[f"{side}_balance"] = df[side].map(bal["balance"]).fillna(0.0)
        f[f"{side}_share"] = df[side].map(bal["share"]).fillna(0.0)

    # 3. market state. A missing row value is replaced by its expectation for that date
    # (the daily mean); this also covers the December chart rows, which have neither.
    mk = ctx.market.reindex(df["date"]).set_index(df.index)
    row_mi = df["market_index"] if "market_index" in df else pd.Series(np.nan, index=df.index)
    row_qs = df["quote_signal"] if "quote_signal" in df else pd.Series(np.nan, index=df.index)
    f["market_index"] = row_mi.fillna(mk["mkt_daily"])
    f["quote_signal"] = row_qs.fillna(mk["qs_daily"])
    f["qs_7d"] = mk["qs_7d"]

    # 4. calendar
    f["dow"] = df["date"].dt.day_of_week.astype("int8")
    f["days_to_month_end"] = (df["date"].dt.days_in_month - df["date"].dt.day).astype("int8")

    # backbone-only columns
    f["mkt_daily"] = mk["mkt_daily"]
    f["mkt_28d"] = mk["mkt_28d"]
    f[TREND_COL] = (df["date"] - TIME_ORIGIN).dt.days / 30.4375
    return f


def tree_features(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in NON_TREE]
