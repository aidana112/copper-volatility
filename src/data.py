"""Загрузка, очистка и проверка данных. Запуск: python -m src.data"""
import io

import numpy as np
import pandas as pd
import requests

from src import config as c

YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{}"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
OHLC = ["open", "high", "low", "close"]


def fetch_yahoo(ticker: str) -> pd.DataFrame:
    """Дневные цены с Yahoo Finance: дата, OHLC и объём."""
    params = {
        "period1": int(pd.Timestamp(c.START, tz="UTC").timestamp()),
        "period2": int((pd.Timestamp(c.END, tz="UTC") + pd.Timedelta(days=1)).timestamp()),
        "interval": "1d",
    }
    r = requests.get(YAHOO.format(ticker), params=params,
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    df = pd.DataFrame(res["indicators"]["quote"][0])[OHLC + ["volume"]]
    # Время приходит в секундах UTC, дата торгов определяется по Нью-Йорку.
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True)
    df.insert(0, "date", ts.tz_convert("America/New_York").strftime("%Y-%m-%d"))
    return df


def fetch_fred(series: str) -> pd.DataFrame:
    r = requests.get(FRED, params={"id": series, "cosd": c.START, "coed": c.END}, timeout=60)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text)).set_axis(["date", "value"], axis=1)


def download(force: bool = False) -> None:
    """Скачивает файлы в data/raw. Уже скачанные не перезаписываются."""
    c.RAW.mkdir(parents=True, exist_ok=True)
    jobs = {
        "copper": lambda: fetch_yahoo("HG=F"),
        "dxy": lambda: fetch_yahoo("DX-Y.NYB"),
        "brent": lambda: fetch_fred("DCOILBRENTEU"),
        "vix": lambda: fetch_fred("VIXCLS"),
    }
    for name, job in jobs.items():
        path = c.RAW / f"{name}.csv"
        if force or not path.exists():
            job().to_csv(path, index=False)


def clean_copper(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает очищенный ряд меди и журнал: проблема, строк, решение."""
    df = raw.copy()
    log = []

    def note(problem, rows, decision):
        log.append({"проблема": problem, "строк": int(rows), "решение": decision})

    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    note("Дата хранится как текст", len(df), "перевести в datetime с явным форматом")

    empty = df["close"].isna()
    note("Нет цены закрытия", empty.sum(),
         "удалить: торгов не было или цена не записана, выдумывать цену нельзя")
    df = df[~empty]

    dup = df.duplicated("date", keep="last")
    note("Повтор даты", dup.sum(), "оставить последнюю запись дня")
    df = df[~dup].sort_values("date")

    bad = (df[OHLC] <= 0).any(axis=1)
    note("Цена не больше нуля", bad.sum(), "удалить: такая цена невозможна")
    df = df[~bad]

    out = (df["close"] > df["high"]) | (df["close"] < df["low"])
    note("Закрытие вне диапазона дня", out.sum(),
         "оставить, расширить high и low до close: расчётная цена биржи "
         "может отличаться от сделок дня")
    df["high"] = df[OHLC].max(axis=1)
    df["low"] = df[OHLC].min(axis=1)

    note("Нулевой объём", (df["volume"] == 0).sum(),
         "оставить: цена закрытия есть, а объём в расчётах не участвует")

    ret = np.log(df["close"]).diff()
    note("Дневное изменение больше 10%", (ret.abs() > 0.10).sum(),
         "оставить: это рыночные события, без них волатильность будет занижена")

    gap = df["date"].diff().dt.days
    note("Перерыв между торгами больше 5 дней", (gap > 5).sum(),
         "оставить: дни без торгов не заполняются")
    return df.reset_index(drop=True), pd.DataFrame(log)


def merge_factors(copper: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Добавляет доллар, нефть и VIX. Пропуск заполняется только прошлым значением."""
    df = copper.copy()
    log = []
    for name, col in [("dxy", "close"), ("brent", "value"), ("vix", "value")]:
        f = pd.read_csv(c.RAW / f"{name}.csv", parse_dates=["date"])
        f = f[["date", col]].rename(columns={col: name}).dropna().drop_duplicates("date")
        missing = (~df["date"].isin(f["date"])).sum()
        df = pd.merge_asof(df, f.sort_values("date"), on="date",
                           tolerance=pd.Timedelta(days=10))
        log.append({"проблема": f"Нет значения {name} в день торгов медью",
                    "строк": int(missing),
                    "решение": "взять последнее известное значение не старше 10 дней: "
                               "будущее не используется"})
    return df, pd.DataFrame(log)


def validate(df: pd.DataFrame) -> None:
    """Останавливает расчёт, если данные нарушают хотя бы одно условие."""
    checks = {
        "не меньше 5000 строк": len(df) >= 5000,
        "даты уникальны и возрастают": df["date"].is_unique and df["date"].is_monotonic_increasing,
        "даты внутри периода": df["date"].between(c.START, c.END).all(),
        "нет пропусков": not df.isna().any().any(),
        "цены положительны": (df[OHLC + ["dxy", "brent", "vix"]] > 0).all().all(),
        "low <= close <= high": ((df["low"] <= df["close"]) & (df["close"] <= df["high"])).all(),
        "нет скачков больше 40% за день": np.log(df["close"]).diff().abs().max() < 0.40,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError("Проверка данных не пройдена: " + "; ".join(failed))


def load() -> pd.DataFrame:
    """Очищенные данные. При первом запуске сама скачивает и чистит их."""
    if not (c.PROCESSED / "prices.csv").exists():
        main()
    return pd.read_csv(c.PROCESSED / "prices.csv", parse_dates=["date"])


def main() -> None:
    download()
    raw = pd.read_csv(c.RAW / "copper.csv")
    copper, log1 = clean_copper(raw)
    df, log2 = merge_factors(copper)
    validate(df)
    c.PROCESSED.mkdir(parents=True, exist_ok=True)
    c.REPORTS.mkdir(exist_ok=True)
    df.to_csv(c.PROCESSED / "prices.csv", index=False)
    log = pd.concat([log1, log2], ignore_index=True)
    log.to_csv(c.REPORTS / "cleaning_log.csv", index=False, encoding="utf-8-sig")
    print(log[["проблема", "строк"]].to_string(index=False))
    print(f"Было строк: {len(raw)}, осталось: {len(df)}")


if __name__ == "__main__":
    main()
