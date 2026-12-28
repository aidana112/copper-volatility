import numpy as np

from src.decision import threshold


def test_known_value():
    # Пример из книги Диксита и Пиндайка: r = delta = 4%, sigma = 20% -> порог 2.
    assert np.isclose(threshold(0.2, 0.04, 0.04), 2.0)


def test_threshold_grows_with_volatility():
    assert (np.diff(threshold(np.linspace(0.1, 0.6, 20), 0.05, 0.04)) > 0).all()
