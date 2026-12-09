# ADR-0003: Trend backbone + LightGBM on log rate-per-mile

**Status:** Accepted
**Date:** 2026-12-09

## Context

- Rates are multiplicative: distance curve × equipment × lane × market × time.
  The distance elasticity of rate-per-mile is a stable −0.13 in every month.
- In well-modelled weeks the backtest error has a standard deviation of only
  **~1.25%**. The data is close to deterministic, so systematic errors (bias,
  extrapolation) matter far more than variance.
- **Rate creep:** controlling for market index, quote signal and month-end, rates rise
  ~0.4–0.7% per month. Tree models cannot extrapolate time. Without a trend term they
  predict the next window at the historical average level, which gave a **−1.8% bias**
  in backtests.
- **Temporal overfitting:** rolling market levels, momentum and daily volume each look
  sensible, but together they give every date a unique fingerprint. Trees then memorise
  day-specific noise that does not carry forward.
- Market index and time are nearly collinear inside a steadily rising window
  (Jan–Jun). They separate only once the market has risen *and* fallen, which the
  final Jan–Oct training window covers.

## Decision

```
log(rate / distance) = slope · t_months             <- OLS trend backbone (extrapolates)
                     + GBM(load, geography, market, calendar features)
```

1. **Target:** log rate-per-mile. It removes ~95% of raw variance and makes errors
   relative.
2. **Trend backbone:** weighted OLS of the target on a log-linear design (distance curve,
   equipment, market level, 28-day market, quote signal, month-end, time). Only the
   **time slope** is used. It is subtracted before boosting and added back at
   prediction time.
3. **GBM ensemble (revised, see "Revision 1" below):** two members averaged in log
   space, each over 3 seeds: `linear` (LightGBM with linear models in the leaves, smooth
   along continuous axes) and `cat` (CatBoost, RMSE loss, symmetric trees with ordered
   boosting).
4. **Features:** physics, coordinates, network balance, row market index, row and
   7-day quote signal, weekday, days to month-end. Month, time index and
   date-fingerprint features are **excluded from the trees**.

## Options Considered (evidence: `artifacts/ablation.csv`)

| Option | MAPE | Bias | Fold 3 | Verdict |
|---|---|---|---|---|
| A. Log-linear OLS | 4.15% | −2.83% | 5.19% | too rigid |
| B. GBM, all features | 3.38% | −1.76% | 3.51% | biased; memorises dates |
| C. GBM, slim features | 2.42% | −1.32% | 2.31% | still cannot extrapolate the trend |
| **D. Trend backbone + slim GBM** | **2.03%** | **−0.75%** | **1.28%** | **chosen** |
| E. Full log-linear backbone + GBM residual | 2.43% | −0.75% | 2.99% | global market elasticity mis-extrapolates |
| F. City IDs as categoricals | 3.52% | | | worse, and useless for unseen cities |
| G. Recency weighting | 3.43% | | | discards information and adds bias |
| H. CatBoost member | 1.97% | −0.78% | 1.24% | first deferred (100 MB install on a ~75 kB/s link), then tested and **adopted** in Revision 1 |

## Trade-off Analysis
- **D vs E:** E fixes the fold where market and time are confounded (fold 2), but
  breaks the fold that most resembles deployment (fold 3). The final Jan–Oct window
  is not confounded, so D's local, nonparametric market response is the safer
  choice.
- **Trend extrapolation risk:** the slope is small (≤0.7% per month) and the horizon is
  ≤2 months, so the worst-case contribution is about ±1.4%. That is smaller than the
  bias it removes.

## Consequences
- Easier: new cities, missing inputs and chart rows all go through one feature path.
- Harder: the trend is a modelling assumption. If rates turn down in Nov–Dec while
  the market index does not, predictions will run high by at most one month's slope.
- Revisit: per-equipment trends, and conformal prediction intervals for pricing
  guardrails.

## Revision 1: ensemble members (CatBoost added)

**Trigger:** better network access made CatBoost installable, so the deferred
option H was tested properly.

**Method:** 4 learners (LightGBM Huber, LightGBM linear-tree, CatBoost RMSE, CatBoost
Huber) and all 15 equal-weight log-space blends, on the same backtest folds, split and
cold-start cities. The decision rule was fixed before the run: lowest mean MAPE,
significant against the incumbent by paired bootstrap, and no regression above 0.1 pp
on Sep–Oct or unseen cities. Full results: section 6 of `reports/freight_rate_report.pdf`.
Reproduce with `python -m freight_rate.compare run`, then `decide`.

| Candidate | MAPE | Sep–Oct | Unseen | Verdict |
|---|---|---|---|---|
| **LGB linear-tree + CatBoost RMSE** | **1.97%** | **1.24%** | **2.05%** | **shipped** |
| LGB Huber + LGB linear-tree + CatBoost RMSE | 1.98% | 1.25% | 2.05% | third member, no gain |
| LGB Huber + LGB linear-tree (previous) | 2.02% | 1.28% | 2.06% | replaced |
| CatBoost Huber | 2.22% | 1.70% | 2.37% | worst single learner |

- **Significance:** the shipped model vs the previous one differs by −0.043 pp in
  per-load APE (95% CI −0.050 to −0.036).
- **Why it works:** the members are strong in different regimes. LGB linear-tree is
  best in the rising market (1.36% vs 1.68%), CatBoost is best in the crash (3.10% vs
  3.41%), and on Sep–Oct the blend beats both (1.24% vs 1.28% and 1.29%).
- **Bug found and fixed:** CatBoost Huber first diverged (≈500% MAPE). CatBoost does
  not boost from the mean for Huber, so every initial residual sat outside δ, where the
  Hessian is zero, and the Newton steps exploded. Fix: centre the target for all
  CatBoost members. CatBoost RMSE results were unchanged. A guard now excludes any
  candidate whose fold MAPE exceeds 10%.
- **Cost:** about 5 min per backtest fit for the shipped pair, versus ~1 min before.
  Accuracy decides at this scale.
