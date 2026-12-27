import numpy as np
import pandas as pd
import pytest

from src.data import clean_copper, validate


def raw_sample():
    return pd.DataFrame({
        "date": ["2020-01-02", "2020-01-03", "2020-01-03", "2020-01-06"],
        "open": [2.0, 2.1, 2.1, np.nan],
        "high": [2.1, 2.2, 2.2, np.nan],
        "low": [1.9, 2.0, 2.0, np.nan],
        "close": [2.0, 2.3, 2.3, np.nan],
        "volume": [10, 0, 0, np.nan],
    })


def test_clean_removes_empty_and_duplicates():
    df, log = clean_copper(raw_sample())
    rows = log.set_index("проблема")["строк"]
    assert len(df) == 2
    assert rows["Нет цены закрытия"] == 1
    assert rows["Повтор даты"] == 1
    assert (df["close"] <= df["high"]).all()


def test_validate_stops_on_missing_value():
    dates = pd.bdate_range("2001-01-01", periods=5000)
    df = pd.DataFrame({"date": dates})
    for col in ["open", "high", "low", "close", "dxy", "brent", "vix"]:
        df[col] = 1.0
    df["volume"] = 1
    validate(df)
    df.loc[10, "vix"] = np.nan
    with pytest.raises(ValueError, match="нет пропусков"):
        validate(df)
