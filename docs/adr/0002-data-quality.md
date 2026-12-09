# ADR-0002: Data-quality handling

**Status:** Accepted
**Date:** 2026-12-09

## Context: findings from EDA

| # | Issue | Evidence | Rows (train / val) |
|---|-------|----------|--------------------|
| 1 | **Corrupted labels** | Rate ÷ robust baseline forms two clusters separated by an empty gap: **0.15–0.45×** and **2–6×**. Clean rows sit within 0.75–1.3×. | 677 rows, 1.4% of train |
| 2 | **Negative weights** | Values such as −47,500 and −32,048. The rates on these loads match normal loads (median ratio 1.006), so this is a sign-flip entry error. | 292 / 145 |
| 3 | **Weight capped at 47,500** | 1,191 rows exactly at the cap, so the true weight is ≥ 47,500. | 1,191 / 297 |
| 4 | **Missing weight** | Rates on these loads are normal. | 300 / 165 |
| 5 | **Missing market_index** | ~0.8% per month, random. | 374 / 249 |
| 6 | **Noisy per-row market_index** | Within a day, rows deviate by σ≈0.025 around the daily mean. That deviation has ~0 correlation with the rate (0.047), while the daily level does (0.29). | all |
| 7 | **Unseen cities** | 8 cities appear only in validation. | 0 / 1,447 |
| 8 | **Chart rows lack inputs** | `december_chart_inputs.csv` has no coordinates, `market_index` or `quote_signal`. | 31 |

## Decision

| # | Treatment | Why |
|---|-----------|-----|
| 1 | Fit a log-linear baseline (distance, equipment, daily market) with 3 rounds of trimming. **Drop training rows more than 1.6× away from it.** Never touch validation. | The clusters are separated by a gap, so any factor between 1.4 and 2 gives the same split. Training on these rows would teach the model noise. Huber loss adds a second line of defence. |
| 2 | `weight = abs(weight)`, plus a `weight_was_negative` flag | Restores the true value; the flag lets the model check that the sign carried no information. |
| 3 | Keep the value, add `weight_is_capped` | The true weight is unknown but heavy; the flag lets trees treat it separately. |
| 4, 5 | Leave as NaN, add flags | LightGBM learns the best direction for missing values. Market level comes from the daily series, so a missing per-row value costs nothing. |
| 6 | **Rebuild a de-noised daily market series** (mean of ~160 rows/day across train+val inputs), plus 7/28-day smooths and momentum | Averaging cuts the noise by ~√160. The per-row deviation is kept as a feature in case it carries any signal. |
| 7 | Represent cities by **coordinates and network balance**, not IDs | Trees can place a new city by its latitude/longitude next to its known neighbours. |
| 8 | Look up coordinates from the city table and market state from the daily series for that date | Market state belongs to the *date*, not the load. |

## Consequences
- The validation predictions contain no special handling for label noise: the scorer
  may keep corrupted rows, and those errors are unavoidable for any model.
- The filter threshold is a single constant (`config.OUTLIER_FACTOR`), and the backtest
  reports metrics with and without corrupted labels.
