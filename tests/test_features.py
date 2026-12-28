import numpy as np
import pandas as pd

from src import config as c
from src.features import build_features, build_target
from src.train import split


def prices(n=1200):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"date": pd.bdate_range("2016-01-01", periods=n)})
    for col, start in [("close", 3), ("dxy", 90), ("brent", 60), ("vix", 20)]:
        df[col] = start * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df["high"], df["low"] = df["close"] * 1.01, df["close"] * 0.99
    return df


def test_future_does_not_change_features():
    """Если удалить всё будущее, признаки на дату прогноза остаются теми же."""
    df = prices()
    full, cut = build_features(df), build_features(df.iloc[:800])
    pd.testing.assert_frame_equal(full.iloc[:800], cut, check_freq=False)


def test_train_answers_end_before_test():
    df = prices()
    x_train, _, x_test, _ = split(build_features(df), build_target(df))
    days = pd.Index(df["date"])
    last_answer = days.get_loc(x_train.index[-1]) + c.HORIZON
    assert last_answer <= days.get_loc(x_test.index[0])
