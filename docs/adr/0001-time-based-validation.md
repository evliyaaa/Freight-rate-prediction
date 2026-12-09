# ADR-0001: Forward-in-time validation with a cold-start check

**Status:** Accepted
**Date:** 2026-12-09
**Deciders:** ML engineer (author), Spotter reviewers

## Context

- `train_test.csv` contains 48,000 labelled loads dated **2025-01-01 → 2025-10-31**.
- `validation.csv` contains 12,000 unlabelled loads dated **2025-11-01 → 2025-12-31**.
  The job is therefore a **forecast 1–2 months past the last label**, not interpolation.
- `market_index` follows market regimes (rises from 0.91 to 1.30 between Jan and May,
  then drops sharply to 0.87 by Sep). Any validation that lets the model see days
  *after* the test rows lets it read the regime off neighbouring days and inflates scores.
- 8 of the 72 cities in validation (Chicago, Charlotte, Knoxville, Laredo, Norfolk,
  San Diego, Allentown, Jackson) **never appear in training**. They touch 1,447
  validation loads (12%).
- About 1.4% of labels (677 rows) are corrupted (see ADR-0002), so a score on raw labels mixes
  model error with label error that no model can predict.

## Decision

1. **Rolling-origin backtest with a 2-month horizon**, matching the deployment gap:

   | Fold | Train | Test |
   |------|-------|------|
   | 1 | Jan–Apr | May–Jun |
   | 2 | Jan–Jun | Jul–Aug |
   | 3 | Jan–Aug | Sep–Oct (closest analogue to Nov–Dec) |

2. **Cold-start scenario inside each fold**: hide 8 random cities from training, then
   score the test loads that touch them. This measures performance on the
   unseen-city slice of validation directly.
3. **Report two label views**: clean test labels (model skill, used for decisions) and
   all labels (what an external scorer that keeps corrupted rows will see).
4. **Metrics**: MAPE (primary; rates span $57 to $25k, so relative error is the
   comparable quantity), MAE in dollars, RMSE, and aggregate bias %.
5. **Final model**: retrain on all of Jan–Oct, keeping the hyper-parameters chosen in
   the backtest, so the most recent market regime is inside the training window.

## Options Considered

### Option A: Random K-fold
| Dimension | Assessment |
|---|---|
| Complexity | Low |
| Fidelity to deployment | **Poor**: leaks future market state into the past |
| Variance of estimate | Low |

**Pros:** cheap and stable. **Cons:** optimistic. It rewards features that memorise
the date, which collapse on Nov–Dec.

### Option B: Single last-2-months holdout
| Dimension | Assessment |
|---|---|
| Complexity | Low |
| Fidelity | Good |
| Variance of estimate | **High**: one regime only |

### Option C: Rolling-origin, 3 folds + cold-start (**chosen**)
| Dimension | Assessment |
|---|---|
| Complexity | Medium: 6 fits per configuration |
| Fidelity | **High**: same horizon, same unseen-city problem |
| Variance of estimate | Medium: three different market regimes (peak, crash, recovery) |

## Trade-off Analysis
Option C costs about 6× the training time of a single holdout. That is still seconds to
minutes at 48k rows. In exchange it tests the model across a rising market, a crash and
a recovery, so a configuration that does well only in one regime is caught early.

## Consequences
- Every feature must be computable *as of the load date*. Calendar month is excluded
  because Nov and Dec never occur in training.
- Context tables built from validation inputs, such as the daily market series, are
  allowed because they use features only and no labels (see ADR-0003).
- Backtest scores are slightly pessimistic for the final model, which trains on more
  data than any fold.
