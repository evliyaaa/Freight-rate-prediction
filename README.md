# Freight Rate Prediction

Predicts `posted_rate` for truckload freight. The model trains on Jan–Oct 2025 (48,000
labelled loads) and predicts Nov–Dec 2025 (12,000 loads) and a fixed December lane.

| Backtest (3 rolling 2-month folds, clean labels) | Value |
|---|---|
| MAPE / MAE | **1.97% / $42.9** |
| MAPE on Sep–Oct (closest analogue to Nov–Dec) | **1.24%** |
| MAPE on loads touching cities unseen in training | 2.05% |
| Log-linear baseline MAPE | 4.15% |

**Model:** a parametric trend backbone plus an equal-weight blend of LightGBM
(linear-tree) and CatBoost on log rate-per-mile. It was chosen from 4 learners and 15
blends with a decision rule fixed before the run. Full write-up:
**[reports/freight_rate_report.pdf](reports/freight_rate_report.pdf)**. For non-technical
readers: [plain-language summary](reports/freight_rate_plain_language_summary.pdf)
([Word](reports/freight_rate_plain_language_summary.docx)).

## Assessment deliverables

| Brief asks for | Where |
|---|---|
| Solution code, dependencies, run instructions | `src/freight_rate/`, `requirements.txt`, this README |
| `validation_predictions.csv` with exactly `load_id,predicted_rate` | [validation_predictions.csv](validation_predictions.csv) (12,000 rows, validated by `score.py`) |
| Filled December chart inputs | [data/december_chart_inputs.csv](data/december_chart_inputs.csv) |
| Report: approach to validate train/test data and split | report sections 4.1–4.2 |
| Report: fixed December chart from the provided `score.py` | report section 8; [scorer_results/candidate_december.png](scorer_results/candidate_december.png) |
| Loom (2–3 min) | recorded separately; outline in [docs/loom_talking_points.md](docs/loom_talking_points.md) |

## How to run

Run the steps in this order. The provided `score.py` validates the final files and
produces the December chart, and the report embeds that exact chart.

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; use bin/activate on macOS/Linux
python -m pip install -r requirements.txt

# 1. fit on all labelled data -> validation_predictions.csv + data/december_chart_inputs.csv (~20 min)
cd src && python -m freight_rate.pipeline predict && cd ..

# 2. provided scorer -> validates both files, writes scorer_results/candidate_december.png
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

# 3. report (refuses to build unless step 2 ran on the current predictions)
cd src && python -m freight_rate.report && cd ..
```

Optional. Each step reproduces evidence already in `artifacts/` and takes about an hour on a laptop:

```bash
cd src
python -m freight_rate.compare run      # 4 learners x 15 blends on the backtest folds
python -m freight_rate.compare decide   # decision rule -> artifacts/model_choice.json
python -m freight_rate.pipeline backtest
```

## How the data connects

```
 data/train_test.csv  (Jan–Oct, labelled) ──┐
                                            ├─► Context (label-free): daily market series,
 data/validation.csv  (Nov–Dec, inputs) ────┤    city coordinates, network balance
                                            │
 data/december_chart_inputs.csv ────────────┘    chart rows take coordinates and market state
   (one lane, 31 days, no market inputs)          for their date from Context

 train ─► clean ─► features ─► trend backbone + LightGBM/CatBoost ─► validation_predictions.csv
                                                                  └► december_chart_inputs.csv ─► score.py ─► chart
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/freight_rate/data.py` | Loading, input repair, corrupted-label filter |
| `src/freight_rate/features.py` | Feature engineering and label-free context tables |
| `src/freight_rate/model.py` | Trend backbone + LightGBM linear-tree / CatBoost ensemble |
| `src/freight_rate/validation.py` | Rolling-origin folds, cold-start cities, metrics |
| `src/freight_rate/pipeline.py` | CLI: `predict`, `backtest`, `all` |
| `src/freight_rate/compare.py` | Model selection: 4 learners, 15 blends, paired bootstrap, decision rule |
| `src/freight_rate/eda.py` | Exploratory and data-quality analysis behind the report |
| `src/freight_rate/report.py` | Builds the single report PDF |
| `docs/adr/` | Decision records: validation (0001), data quality (0002), model (0003) |
| `artifacts/` | Backtest, ablation, model comparison, decision, feature importance, run summary |
| `score.py`, `scorer_results/` | Provided scorer and its December chart |

## Key findings (details and evidence in the report)

1. **Forecast, not interpolation:** validation is the 2 months after the last label.
   Adversarial validation shows a stable load mix (AUC 0.49) but a purely temporal
   market shift (AUC 0.999), so the split is time-based.
2. **Corrupted labels (677, 1.4%)** form two clusters at 0.15–0.45× and 2–6× the
   expected rate. They are removed from training only.
3. **Weights:** 292 sign flips (fixed with `abs`), 1,191 capped at 47,500 (flagged),
   300 missing (NaN + flag).
4. **market_index** = daily market level + row noise, with regimes and a weekly cycle.
   It is de-noised by daily averaging.
5. **Rate creep (~0.5%/month)** beyond the market index. Trees cannot extrapolate it,
   so a parametric trend backbone carries it. Rates also rise ~1.7 pp into month-end.
6. **8 unseen cities** (12% of validation loads) are handled through coordinates and
   price in line with known cities.
