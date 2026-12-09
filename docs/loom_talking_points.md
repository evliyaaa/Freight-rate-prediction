# Loom talking points (2–3 min)

**0:00 Problem framing (15s).** Labels run Jan–Oct and the targets are Nov–Dec, so this
is a 2-month forward forecast. Everything else follows from that.

**0:15 Key EDA findings (35s)**
- Rates are multiplicative. Log rate-per-mile removes ~95% of the variance.
- `market_index` is a daily market level plus row noise. Averaging ~160 loads per day
  recovers the level almost exactly.
- Even after controlling for the market, rates creep up ~0.5% per month, and there is a
  month-end push (+2% from day 1 to day 30).
- 8 validation cities are never seen in training (12% of loads).

**0:50 Data quality (30s).** 677 corrupted labels sit in two clusters (0.15–0.45× and
2–6×) with an empty gap between them and the clean rows. They are dropped from training
only. 292 negative weights are sign flips (abs); 47,500 is a cap (flagged). Missing
values are flagged or imputed with the daily mean. See `data.py` and ADR-0002.

**1:20 Validation and split (30s).** Rolling-origin backtest: Jan–Apr→May–Jun,
Jan–Jun→Jul–Aug, Jan–Aug→Sep–Oct. Each fold also hides 8 random cities to mimic
cold-start. Random K-fold would leak future market state. See `validation.py`.

**1:50 Model choice (35s).** Show the ablation table. Two lessons:
(1) rolling market features fingerprint dates, so trees memorise noise; dropping
them takes MAPE from 3.4% to 2.4%. (2) Trees can't extrapolate the trend, so a
parametric trend backbone plus boosting on the residual brings it to 2.0%.
Then show report section 6.2: 4 learners and 15 blends, with the decision rule
fixed beforehand. LightGBM linear-tree + CatBoost wins (1.97%, and 1.24% on Sep–Oct),
significant by paired bootstrap. The members are strong in different market regimes.
Worth saying: CatBoost Huber first diverged; I diagnosed it (zero Hessian outside δ),
fixed it and added a guard.

**2:25 Code walkthrough (30s).** `pipeline.py prepare()` → `features.Context` (label-free
daily market and city tables) → `model.RateModel.fit` (backbone, then boosting) →
December chart rows take market state from their date. Then run `score.py`, and close
on its chart: weekly cycle, gentle upward trend, month-end rise.
