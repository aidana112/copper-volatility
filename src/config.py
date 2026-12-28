"""Пути, даты и константы проекта."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

# Конец периода зафиксирован, чтобы повторный запуск давал те же числа.
START = "2000-08-30"
END = "2026-12-24"

TRADING_DAYS = 252   # торговых дней в году
HORIZON = 63         # горизонт прогноза, торговых дней (около квартала)
TEST_START = "2019-01-01"   # с этой даты начинается отложенный период
ALPHA = 0.05
RANDOM_STATE = 42
