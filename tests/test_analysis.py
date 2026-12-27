import numpy as np
import pandas as pd

from src import config as c
from src.analysis import cohort_table, quarters


def prices(n=900):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"date": pd.bdate_range("2010-01-01", periods=n)})
    df["close"] = 3 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    df["dxy"], df["vix"] = 90 + rng.normal(0, 1, n), 20.0
    return df


def test_growing_price_keeps_all_entries():
    df = prices()
    df["close"] = np.arange(1, len(df) + 1)
    kept = cohort_table(df).drop(columns="n").stack().dropna()
    assert len(kept) > 0 and (kept == 100).all()


def test_quarters_do_not_overlap():
    df = prices()
    pos = df.reset_index().set_index("date")["index"].loc[quarters(df)["date"]]
    assert (np.diff(pos) == c.HORIZON).all()


def test_vol_next_uses_only_next_quarter():
    df = prices()
    q = quarters(df)
    i = df.index[df["date"] == q["date"][0]][0]
    r = np.log(df["close"]).diff().iloc[i + 1:i + 1 + c.HORIZON]
    assert np.isclose(q["vol_next"][0], np.sqrt((r ** 2).mean() * c.TRADING_DAYS))
