"""Признаки на дату прогноза и ответ за следующие 63 торговых дня."""
import numpy as np
import pandas as pd

from src import config as c
from src.analysis import realized_vol

FEATURES = {
    "vol_5": "волатильность меди за 5 дней",
    "vol_21": "волатильность меди за 21 день",
    "vol_63": "волатильность меди за 63 дня",
    "vol_252": "волатильность меди за год",
    "range_21": "размах цен внутри дня за 21 день",
    "ret_63": "изменение цены меди за 63 дня",
    "vix": "VIX",
    "dxy_vol_63": "волатильность доллара за 63 дня",
    "brent_vol_63": "волатильность нефти за 63 дня",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Все признаки считаются только по дню t и дням до него.

    Волатильности и VIX берутся в логарифмах: их распределения вытянуты вправо.
    """
    ret = np.log(df["close"]).diff()
    # Оценка Паркинсона: волатильность по максимуму и минимуму дня.
    parkinson = np.log(df["high"] / df["low"]) ** 2 / (4 * np.log(2))
    x = pd.DataFrame({f"vol_{w}": np.log(realized_vol(ret, w).clip(lower=0.01))
                      for w in (5, 21, 63, 252)})
    x["range_21"] = np.log(np.sqrt(parkinson.rolling(21).mean() * c.TRADING_DAYS))
    x["ret_63"] = np.log(df["close"]).diff(63)
    x["vix"] = np.log(df["vix"])
    x["dxy_vol_63"] = np.log(realized_vol(np.log(df["dxy"]).diff(), 63))
    x["brent_vol_63"] = np.log(realized_vol(np.log(df["brent"]).diff(), 63))
    x.index = pd.Index(df["date"], name="date")
    return x[list(FEATURES)]


def build_target(df: pd.DataFrame) -> pd.Series:
    """Годовая волатильность за 63 торговых дня после дня t."""
    ret = np.log(df["close"]).diff()
    y = realized_vol(ret, c.HORIZON).shift(-c.HORIZON)
    y.index = pd.Index(df["date"], name="date")
    return y.rename("target")
