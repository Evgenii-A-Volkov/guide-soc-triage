"""Project-wide paths and constants.

Every path is built from the repository root, so the code runs from any clone location.
"""
import json
import math
import numbers
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

DB_PATH = PROCESSED_DIR / "guide.duckdb"

KAGGLE_DATASET = "Microsoft/microsoft-security-incident-prediction"
RAW_FILES = {
    "train": "GUIDE_Train.csv",
    "test": "GUIDE_Test.csv",
    "queue": "GUIDE_Test_Queue_Rankings.csv",
}

SEED = 42


# Run times of the machine that ran a step are not results: they depend on the hardware and on its load.
RUN_TIME_KEY = re.compile(r"(total_|fit_|count_|fold\d+_)?seconds(_total)?")


def json_safe(x):
    """Copy of x in which every non-finite number (NaN, +-inf; Python or NumPy floats) is None and every run-time
    field (seconds, fit_seconds, count_seconds, fit_seconds_total, fold<k>_seconds) is left out."""
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items() if not (isinstance(k, str) and RUN_TIME_KEY.fullmatch(k))}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, numbers.Real) and not isinstance(x, numbers.Integral) and not math.isfinite(x):
        return None
    return x


def to_json(obj, **kwargs):
    """json.dumps that writes undefined values as null (standard JSON) instead of the bare token NaN and leaves out
    run-time fields (see json_safe)."""
    return json.dumps(json_safe(obj), allow_nan=False, **kwargs)
