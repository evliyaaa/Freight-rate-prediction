"""End-to-end pipeline.

    python -m freight_rate.pipeline backtest   # time-based validation report
    python -m freight_rate.pipeline predict    # fit on all labelled data, write outputs
    python -m freight_rate.pipeline all        # both
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from . import config, data, model, validation
from .features import Context, make_features, tree_features

SEEDS = (11, 22, 33)


def prepare():
    train = data.clean_inputs(data.load(config.TRAIN_FILE))
    valid = data.clean_inputs(data.load(config.VALIDATION_FILE))
    ctx = Context.build(train, valid)  # label-free context from all feature rows
    X_train = make_features(train, ctx)
    train["mkt_daily"] = X_train["mkt_daily"]
    is_bad = data.flag_label_outliers(train).to_numpy()
    y = model.to_target(train[config.TARGET], train["distance"])
    return train, valid, ctx, X_train, y, is_bad


def backtest(seeds=SEEDS) -> pd.DataFrame:
    train, _, _, X, y, is_bad = prepare()
    rate = train[config.TARGET].to_numpy()
    feats = tree_features(X)
    rows = []
    for fold, tri, tei in validation.time_folds(train["date"]):
        cold = validation.cold_cities(train, seed=len(rows))
        touches = (train["pickup"].isin(cold) | train["delivery"].isin(cold)).to_numpy()
        fit_ix = tri[~is_bad[tri]]
        for scenario, ix in (("all lanes", fit_ix), ("unseen cities", fit_ix[~touches[fit_ix]])):
            m = model.RateModel(feats, seeds=seeds).fit(X.iloc[ix], y[ix])
            pred = model.from_target(m.predict(X.iloc[tei]), train["distance"].iloc[tei])
            sel = ~is_bad[tei] & (touches[tei] if scenario == "unseen cities" else True)
            row = {"fold": fold, "scenario": scenario, "n": int(sel.sum())}
            row.update(validation.metrics(rate[tei][sel], pred[sel]))
            if scenario == "all lanes":
                row["MAE incl. corrupted labels"] = validation.metrics(rate[tei], pred)["MAE"]
            rows.append(row)
            print(f"  {fold} [{scenario}] MAPE={row['MAPE%']:.2f}%  MAE=${row['MAE']:.1f}", flush=True)
    res = pd.DataFrame(rows)
    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    res.to_csv(config.ARTIFACT_DIR / "backtest.csv", index=False)
    return res


def predict(seeds=SEEDS) -> None:
    train, valid, ctx, X, y, is_bad = prepare()
    feats = tree_features(X)
    t0 = time.time()
    m = model.RateModel(feats, seeds=seeds).fit(X[~is_bad], y[~is_bad])
    print(f"Fitted on {int((~is_bad).sum()):,} clean loads ({int(is_bad.sum())} corrupted labels removed) in {time.time() - t0:.0f}s")

    # ---- 12,000 validation loads ------------------------------------------------------
    pv = model.from_target(m.predict(make_features(valid, ctx)), valid["distance"])
    template = pd.read_csv(config.TEMPLATE_FILE)
    out = template[[config.ID]].merge(
        pd.DataFrame({config.ID: valid[config.ID], "predicted_rate": np.round(pv, 2)}), on=config.ID, how="left"
    )
    assert out["predicted_rate"].notna().all() and len(out) == 12_000
    out.to_csv(config.PREDICTIONS_FILE, index=False)
    print(f"Wrote {config.PREDICTIONS_FILE.name}: {len(out):,} rows")

    # ---- fixed December chart -----------------------------------------------------------
    # The chart rows carry no market_index/quote_signal. Market state is a property of the
    # date, not the load, so the de-noised daily market series (built from validation
    # inputs) supplies it; quote_signal falls back to its daily mean.
    dec_raw = pd.read_csv(config.DECEMBER_FILE)
    dec = data.clean_inputs(dec_raw.assign(date=pd.to_datetime(dec_raw["date"])))
    pdec = model.from_target(m.predict(make_features(dec, ctx)), dec["distance"])
    dec_raw["predicted_rate"] = np.round(pdec, 2)
    dec_raw.to_csv(config.DECEMBER_FILE, index=False)
    print(f"Wrote {config.DECEMBER_FILE.name}: {len(dec_raw)} rows, ${pdec.min():,.0f}-${pdec.max():,.0f}")

    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    m.feature_importance().to_csv(config.ARTIFACT_DIR / "feature_importance.csv", header=["gain_share"])
    (config.ARTIFACT_DIR / "run_summary.json").write_text(
        json.dumps(
            {
                "train_rows_clean": int((~is_bad).sum()),
                "label_outliers_removed": int(is_bad.sum()),
                "validation_pred_mean": float(pv.mean()),
                "december_pred": dict(zip(dec_raw["date"].astype(str), dec_raw["predicted_rate"])),
            },
            indent=2,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["backtest", "predict", "all"])
    ap.add_argument("--fast", action="store_true", help="single seed (quick iteration)")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.fast else SEEDS
    if args.command in ("backtest", "all"):
        res = backtest(seeds)
        print(res.groupby("scenario").mean(numeric_only=True).round(3).to_string())
    if args.command in ("predict", "all"):
        predict(seeds)


if __name__ == "__main__":
    main()
