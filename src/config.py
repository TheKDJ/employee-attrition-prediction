"""Shared settings. All paths are relative to the repo root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
RESULTS = ROOT / "results"
SEED = 42
TEST_SIZE = 0.20
