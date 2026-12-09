"""Model comparison: every candidate learner and every equal-weight blend of them, scored
on the same rolling-origin backtest + cold-start split as the pipeline (ADR-0001).

    python -m freight_rate.compare run      # fit members per fold -> metrics + per-load preds
    python -m freight_rate.compare decide   # apply the decision rule -> artifacts/model_choice.json

Each member is fitted once per fold and scenario. Blends are averaged in log space from
those same fits, so every combination is compared on identical data and seeds.

Decision rule (fixed before looking at results):
1. rank every candidate by mean MAPE over the 3 time folds (clean labels);
2. the top candidate replaces the incumbent only if a paired bootstrap of per-load APE
   differences has its 95% CI entirely below zero;
3. and it must not regress by more than 0.1 pp on the deployment-analogue fold (Sep-Oct)
   or on loads touching unseen cities. Otherwise the simpler incumbent is kept.
Any candidate whose MAPE exceeds 10% on some fold is a failed fit and is not ranked.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd

from . import config, model, validation
from .features import tree_features
from .pipeline import prepare

CANDIDATES = ("huber", "linear", "cat", "cat_huber")
LABELS = {
    "huber": "LightGBM Huber",
    "linear": "LightGBM linear-tree",
    "cat": "CatBoost RMSE",
    "cat_huber": "CatBoost Huber",
}
model.MEMBERS.setdefault("cat_huber", {**model.MEMBERS["cat"], "loss_function": "Huber:delta=0.15"})
METRICS_FILE = config.ARTIFACT_DIR / "model_comparison.csv"
PREDS_FILE = config.ARTIFACT_DIR / "model_comparison_preds.csv"  # intermediate, git-ignored
CHOICE_FILE = config.ARTIFACT_DIR / "model_choice.json"
INCUMBENT = "huber+linear"
TOLERANCE_PP = 0.10
DIVERGED_MAPE = 10.0
DEPLOY_FOLD = "MAPE 2025-09..2025-11"


def combos(members=CANDIDATES):
    for k in range(1, len(members) + 1):
        yield from itertools.combinations(members, k)


def label(combo: str) -> str:
    return " + ".join(LABELS[m] for m in combo.split("+"))


def run(seeds=(11,)) -> pd.DataFrame:
    train, _, _, X, y, bad = prepare()
    rate = train[config.TARGET].to_numpy()
    feats = tree_features(X)
    rows, preds, timing = [], [], {m: 0.0 for m in CANDIDATES}
    for i, (fold, tri, tei) in enumerate(validation.time_folds(train["date"])):
        cold = validation.cold_cities(train, seed=2 * i)
        touches = (train.pickup.isin(cold) | train.delivery.isin(cold)).to_numpy()
        fit_ix = tri[~bad[tri]]
        for scen, ix in (("all lanes", fit_ix), ("unseen cities", fit_ix[~touches[fit_ix]])):
            per = {}
            for member in CANDIDATES:
                t0 = time.time()
                m = model.RateModel(feats, members=(member,), seeds=seeds).fit(X.iloc[ix], y[ix])
                per[member] = m.predict(X.iloc[tei])
                timing[member] += time.time() - t0
            sel = ~bad[tei] & (touches[tei] if scen == "unseen cities" else True)
            dist = train["distance"].iloc[tei]
            for combo in combos():
                p = model.from_target(np.mean([per[c] for c in combo], axis=0), dist)
                rows.append(dict(combo="+".join(combo), n_members=len(combo), fold=fold, scenario=scen,
                                 **validation.metrics(rate[tei][sel], p[sel])))
            preds.append(pd.DataFrame({"fold": fold, "scenario": scen, "row": tei[sel], "actual": rate[tei][sel],
                                       **{m: model.from_target(per[m], dist)[sel] for m in CANDIDATES}}))
            print(f"  {fold} [{scen}] done", flush=True)
    res = pd.DataFrame(rows)
    res.attrs["timing"] = timing
    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    res.to_csv(METRICS_FILE, index=False)
    pd.concat(preds).to_csv(PREDS_FILE, index=False)
    pd.Series(timing, name="fit_seconds_total").to_csv(config.ARTIFACT_DIR / "model_comparison_timing.csv")
    return res


def metrics_from_preds(preds: pd.DataFrame) -> pd.DataFrame:
    """Recompute every combo's metrics from saved per-load member predictions.
    Exact: a log-space mean of members equals the geometric mean of their rates."""
    rows = []
    for (fold, scen), g in preds.groupby(["fold", "scenario"], sort=False):
        for combo in combos():
            p = np.exp(np.mean([np.log(g[c].to_numpy()) for c in combo], axis=0))
            rows.append(dict(combo="+".join(combo), n_members=len(combo), fold=fold, scenario=scen,
                             **validation.metrics(g["actual"].to_numpy(), p)))
    return pd.DataFrame(rows)


def refit(member: str, seeds=(11,)) -> pd.DataFrame:
    """Re-run one member on every fold/scenario (e.g. after fixing its config), splice its
    predictions into the saved table and recompute all blend metrics."""
    train, _, _, X, y, bad = prepare()
    feats = tree_features(X)
    preds = pd.read_csv(PREDS_FILE)
    timing = pd.read_csv(config.ARTIFACT_DIR / "model_comparison_timing.csv", index_col=0).iloc[:, 0]
    timing[member] = 0.0
    for i, (fold, tri, tei) in enumerate(validation.time_folds(train["date"])):
        cold = validation.cold_cities(train, seed=2 * i)
        touches = (train.pickup.isin(cold) | train.delivery.isin(cold)).to_numpy()
        fit_ix = tri[~bad[tri]]
        for scen, ix in (("all lanes", fit_ix), ("unseen cities", fit_ix[~touches[fit_ix]])):
            t0 = time.time()
            m = model.RateModel(feats, members=(member,), seeds=seeds).fit(X.iloc[ix], y[ix])
            mask = (preds.fold == fold) & (preds.scenario == scen)
            rows = preds.loc[mask, "row"].to_numpy()
            preds.loc[mask, member] = model.from_target(m.predict(X.iloc[rows]), train["distance"].iloc[rows])
            timing[member] += time.time() - t0
            print(f"  {fold} [{scen}] {member} refit ({time.time() - t0:.0f}s)", flush=True)
    preds.to_csv(PREDS_FILE, index=False)
    timing.to_csv(config.ARTIFACT_DIR / "model_comparison_timing.csv")
    res = metrics_from_preds(preds)
    res.to_csv(METRICS_FILE, index=False)
    return res


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    warm = res[res.scenario == "all lanes"]
    s = warm.groupby("combo")[["MAPE%", "MedAPE%", "MAE", "RMSE", "Bias%"]].mean()
    s["MAPE unseen"] = res[res.scenario == "unseen cities"].groupby("combo")["MAPE%"].mean()
    folds = warm.pivot(index="combo", columns="fold", values="MAPE%")
    s["worst fold"] = folds.max(axis=1)
    s = s.join(folds.add_prefix("MAPE "))
    s["n_members"] = s.index.str.count(r"\+") + 1
    return s.sort_values("MAPE%")


def paired_bootstrap(preds: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap on per-load absolute % error (clean labels, all-lanes scenario).
    Returns mean(APE_a - APE_b) in pp with a 95% CI; negative = `a` is more accurate."""
    d = preds[preds.scenario == "all lanes"]

    def ape(combo):
        p = np.exp(np.mean([np.log(d[m]) for m in combo.split("+")], axis=0))
        return np.abs(p - d["actual"]) / d["actual"] * 100

    diff = (ape(a) - ape(b)).to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    wins = {f: float((ape(a)[d.fold == f] < ape(b)[d.fold == f]).mean()) for f in d.fold.unique()}
    return {"mean_pp": float(diff.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "share_loads_a_better": float((diff < 0).mean()), "per_fold_win": wins}


def export_backtest(combo: str) -> pd.DataFrame:
    """Write the chosen model's comparison rows as artifacts/backtest.csv (same folds,
    split and cold-start cities as `pipeline backtest`, single seed)."""
    res = pd.read_csv(METRICS_FILE)
    bt = res[res.combo == combo].drop(columns=["combo", "n_members"])
    bt.to_csv(config.ARTIFACT_DIR / "backtest.csv", index=False)
    return bt


def decide() -> dict:
    """Apply the decision rule and persist everything the report needs to explain it."""
    res = pd.read_csv(METRICS_FILE)
    preds = pd.read_csv(PREDS_FILE)
    assert len(res) == (2 ** len(CANDIDATES) - 1) * 3 * 2, "expected 15 combos x 3 folds x 2 scenarios"
    s_all = summarise(res)
    diverged = s_all[s_all["worst fold"] > DIVERGED_MAPE].index.tolist()
    s = s_all.drop(index=diverged)
    best, inc = s.index[0], s.loc[INCUMBENT]
    out = {"best": best, "incumbent": INCUMBENT, "diverged": diverged, "n_test_loads": int((preds.scenario == "all lanes").sum())}
    if best == INCUMBENT:
        out.update(chosen=INCUMBENT, reason="The incumbent already has the lowest mean MAPE.")
    else:
        boot = paired_bootstrap(preds, best, INCUMBENT)
        b = s.loc[best]
        checks = {
            "significant": boot["hi"] < 0,
            "deploy_fold_ok": b[DEPLOY_FOLD] <= inc[DEPLOY_FOLD] + TOLERANCE_PP,
            "unseen_ok": b["MAPE unseen"] <= inc["MAPE unseen"] + TOLERANCE_PP,
        }
        ok = all(checks.values())
        out.update(bootstrap_vs_incumbent=boot, checks={k: bool(v) for k, v in checks.items()},
                   chosen=best if ok else INCUMBENT,
                   reason="Lowest mean MAPE, significant gain, no regression on Sep-Oct or unseen cities."
                   if ok else f"Top candidate failed: {[k for k, v in checks.items() if not v]}; incumbent kept.")
    runner_up = s.index[1] if s.index[0] == out["chosen"] else s.index[0]
    out["runner_up"] = runner_up
    out["bootstrap_vs_runner_up"] = paired_bootstrap(preds, out["chosen"], runner_up)
    out["chosen_members"] = out["chosen"].split("+")
    timing = pd.read_csv(config.ARTIFACT_DIR / "model_comparison_timing.csv", index_col=0).iloc[:, 0]
    out["fit_seconds_6_backtest_fits"] = {k: float(v) for k, v in timing.items()}
    # Incident record: first CatBoost Huber run diverged (fixed by target centring in model.py).
    before = config.ARTIFACT_DIR / "model_comparison_preds_before_fix.csv"
    if before.exists():
        pb = pd.read_csv(before)
        pb = pb[pb.scenario == "all lanes"]
        out["incident_cat_huber"] = {
            "mape_before_fix": float((np.abs(pb["cat_huber"] - pb["actual"]) / pb["actual"]).mean() * 100),
            "worst_ratio_before_fix": float((pb["cat_huber"] / pb["actual"]).max()),
            "mape_after_fix": float(s_all.loc["cat_huber", "MAPE%"]),
        }
    elif CHOICE_FILE.exists():  # keep the record once the large intermediate file is deleted
        prev = json.loads(CHOICE_FILE.read_text())
        if "incident_cat_huber" in prev:
            out["incident_cat_huber"] = prev["incident_cat_huber"]
    CHOICE_FILE.write_text(json.dumps(out, indent=2, default=float))
    export_backtest(out["chosen"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "refit", "decide"])
    ap.add_argument("--member", default="cat_huber", help="member to re-fit (refit command)")
    args = ap.parse_args()
    if args.command in ("run", "refit"):
        res = run() if args.command == "run" else refit(args.member)
        print(summarise(res).round(3).to_string())
    else:
        d = decide()
        print(f"chosen: {d['chosen']} ({d['reason']})")


if __name__ == "__main__":
    main()
