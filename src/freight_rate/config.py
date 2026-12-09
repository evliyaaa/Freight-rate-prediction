"""Central configuration: paths, schema and the few tunable constants."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

TRAIN_FILE = DATA_DIR / "train_test.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEMPLATE_FILE = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_FILE = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_FILE = ROOT / "validation_predictions.csv"

TARGET = "posted_rate"
ID = "load_id"

# Weights above this value are recorded as exactly this value -> sensor/entry cap.
WEIGHT_CAP = 47_500.0

# Label-noise filter: a row is treated as a corrupted label when its rate is more than
# this factor away from a robust baseline. The corrupted rows form two clusters at
# ~0.15-0.45x and ~2-6x the expected rate, while clean rows stay within ~0.75-1.3x,
# so any factor between ~1.4 and ~2 separates them identically.
OUTLIER_FACTOR = 1.6

SEED = 42
