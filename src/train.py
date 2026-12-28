"""Обучение, выбор и проверка моделей. Запуск: python -m src.train"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config as c
from src.data import load
from src.features import FEATURES, build_features, build_target
from src.plots import draw_models


def candidates() -> dict:
    """Модель и сетка параметров. Модели обучаются на логарифме волатильности."""
    def wrap(steps):
        return TransformedTargetRegressor(Pipeline(steps), func=np.log, inverse_func=np.exp)
    return {
        "Гребневая регрессия": (
            wrap([("scale", StandardScaler()), ("model", Ridge())]),
            {"regressor__model__alpha": [1, 10, 100, 1000, 3000, 10_000]}),
        "Случайный лес": (
            wrap([("model", RandomForestRegressor(n_estimators=200, max_features=0.5,
                                                  random_state=c.RANDOM_STATE, n_jobs=4))]),
            {"regressor__model__min_samples_leaf": [63, 126, 252]}),
    }


def rule(x: pd.DataFrame) -> pd.Series:
    """Простое правило: волатильность как за последние 63 дня."""
    return np.exp(x["vol_63"])


def split(x: pd.DataFrame, y: pd.Series):
    """Обучение до TEST_START с зазором 63 дня: ответы обучения не заходят в тест."""
    known = y.notna() & x.notna().all(axis=1)
    x, y = x[known], y[known]
    cut = x.index.searchsorted(pd.Timestamp(c.TEST_START))
    return x.iloc[:cut - c.HORIZON], y.iloc[:cut - c.HORIZON], x.iloc[cut:], y.iloc[cut:]


def block_ci(values: np.ndarray, block: int = 2 * c.HORIZON, n: int = 5000) -> list:
    """95% интервал среднего: выборки из блоков по полгода, ошибки соседних дней связаны."""
    rng = np.random.default_rng(c.RANDOM_STATE)
    size = len(values)
    starts = rng.integers(0, size - block + 1, (n, int(np.ceil(size / block))))
    cumulative = np.concatenate([[0], np.cumsum(values)])
    means = (cumulative[starts + block] - cumulative[starts]).mean(axis=1) / block
    return np.percentile(means, [2.5, 97.5]).tolist()


def error_tables(p: pd.DataFrame) -> pd.DataFrame:
    """Средняя ошибка правила и модели по годам и по уровню будущей волатильности."""
    level = pd.cut(p["fact"], [0, 0.2, 0.3, np.inf], right=False,
                   labels=["ниже 20%", "20–30%", "от 30%"]).astype(str)
    rows = []
    for kind, key in [("год", p.index.year.astype(str)), ("факт", level),
                      ("период", np.where(p.index.year == 2025, "только 2025", "без 2025"))]:
        for name, g in p.groupby(np.asarray(key)):
            rows.append({"срез": kind, "группа": name, "n": len(g),
                         "MAE правила": (g["rule"] - g["fact"]).abs().mean(),
                         "MAE модели": (g["model"] - g["fact"]).abs().mean(),
                         "смещение модели": (g["model"] - g["fact"]).mean()})
    return pd.DataFrame(rows)


def main() -> None:
    df = load()
    x, y = build_features(df), build_target(df)
    x_train, y_train, x_test, y_test = split(x, y)
    cv = TimeSeriesSplit(n_splits=5, gap=c.HORIZON)

    # 1. Выбор модели только по кросс-валидации на обучении.
    folds = [(rule(x_train.iloc[i]) - y_train.iloc[i]).abs().mean() for _, i in cv.split(x_train)]
    rows = [{"способ": "Правило «как за 63 дня»", "MAE CV": np.mean(folds),
             "разброс по блокам": np.std(folds), "параметры": ""}]
    fitted = {}
    for name, (model, grid) in candidates().items():
        search = GridSearchCV(model, grid, cv=cv, scoring="neg_mean_absolute_error")
        search.fit(x_train, y_train)
        fitted[name] = search.best_estimator_
        params = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
        rows.append({"способ": name, "MAE CV": -search.best_score_,
                     "разброс по блокам": search.cv_results_["std_test_score"][search.best_index_],
                     "параметры": str(params)})
    table = pd.DataFrame(rows)
    best = table.iloc[1:].sort_values("MAE CV")["способ"].iloc[0]

    # 2. Тест: выбор уже сделан, результаты теста на него не влияют.
    base = rule(x_test)
    preds = {rows[0]["способ"]: base,
             **{n: pd.Series(m.predict(x_test), x_test.index) for n, m in fitted.items()}}
    table["MAE тест"] = [(preds[n] - y_test).abs().mean() for n in table["способ"]]
    table["выбрана"] = table["способ"] == best

    p = pd.DataFrame({"fact": y_test, "rule": base, "model": preds[best]})
    err_rule, err_model = (p["rule"] - p["fact"]).abs(), (p["model"] - p["fact"]).abs()
    gain = (err_rule - err_model).to_numpy()
    quarters = [gain[i::c.HORIZON].mean() for i in range(c.HORIZON)]

    imp = permutation_importance(fitted[best], x_test, y_test, n_repeats=20,
                                 scoring="neg_mean_absolute_error", random_state=c.RANDOM_STATE)
    importance = pd.DataFrame({"признак": list(FEATURES.values()),
                               "рост MAE": imp.importances_mean,
                               "разброс": imp.importances_std}).sort_values("рост MAE", ascending=False)

    # 3. Для приложения модель с теми же параметрами переобучается на всех известных ответах.
    known = y.notna() & x.notna().all(axis=1)
    final = fitted[best].fit(x[known], y[known])
    last = x.iloc[[-1]]
    metrics = {
        "best": best, "train_rows": len(x_train), "test_rows": len(x_test),
        "train_end": f"{x_train.index[-1]:%Y-%m-%d}", "test_start": f"{x_test.index[0]:%Y-%m-%d}",
        "test_end": f"{x_test.index[-1]:%Y-%m-%d}",
        "mae_rule": err_rule.mean(), "mae_rule_ci": block_ci(err_rule.to_numpy()),
        "mae_model": err_model.mean(), "mae_model_ci": block_ci(err_model.to_numpy()),
        "gain": gain.mean(), "gain_ci": block_ci(gain),
        "gain_share": gain.mean() / err_rule.mean(),
        "gain_quarter_grids": [min(quarters), max(quarters)],
        "last_date": f"{last.index[0]:%Y-%m-%d}", "last_rule": rule(last).iloc[0],
        "last_model": float(final.predict(last)[0]),
    }

    c.MODELS.mkdir(exist_ok=True)
    joblib.dump(final, c.MODELS / "model.joblib")
    save = dict(index=False, encoding="utf-8-sig", float_format="%.4f")
    table.to_csv(c.REPORTS / "models.csv", **save)
    importance.to_csv(c.REPORTS / "importance.csv", **save)
    errors = error_tables(p)
    errors.to_csv(c.REPORTS / "errors.csv", **save)
    p.reset_index().to_csv(c.REPORTS / "test_predictions.csv", **save)
    (c.REPORTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    draw_models(p, errors, importance)
    print(table.round(4).to_string(index=False))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
