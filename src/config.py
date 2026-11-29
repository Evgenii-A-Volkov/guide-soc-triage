"""Project-wide paths and constants.

Every path is built from the repository root, so the code runs from any clone location.
"""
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
