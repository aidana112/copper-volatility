"""Когорты, срезы и проверка гипотез. Запуск: python -m src.analysis"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src import config as c
from src.data import load


def realized_vol(ret: pd.Series, window: int) -> pd.Series:
    """Годовая волатильность по дневным лог-доходностям за window дней."""
    return np.sqrt((ret ** 2).rolling(window).mean() * c.TRADING_DAYS)


# ---------- Когорты ----------

def cohort_table(df: pd.DataFrame, period: str = "30d", windows: int = 12) -> pd.DataFrame:
    """Доля входов, у которых в конце окна k цена не ниже цены входа.

    Вход в проект возможен в любой торговый день, когорта: год входа.
    period="30d": окна по 30 дней от даты входа; "month": концы календарных месяцев.
    Если окно закончилось не для всех входов когорты, ячейка остаётся пустой.
    """
    if period not in ("30d", "month"):
        raise ValueError("period: '30d' или 'month'")
    price = df[["date", "close"]].rename(columns={"date": "end", "close": "later"})
    parts = []
    for k in range(1, windows + 1):
        e = df[["date", "close"]].copy()
        if period == "30d":
            e["end"] = e["date"] + pd.Timedelta(days=30 * k)
        else:
            e["end"] = (e["date"].dt.to_period("M") + k).dt.end_time.dt.normalize()
        e = e[e["end"] <= df["date"].max()]
        e["end"] = e["end"].astype(price["end"].dtype)
        e = pd.merge_asof(e, price, on="end")
        parts.append(pd.DataFrame({"cohort": e["date"].dt.year, "window": k,
                                   "kept": e["later"] >= e["close"]}))
    long = pd.concat(parts)
    grid = long.pivot_table(index="cohort", columns="window", values="kept",
                            aggfunc=["mean", "count"])
    n = df.groupby(df["date"].dt.year).size()
    out = (grid["mean"] * 100).where(grid["count"].eq(n, axis=0)).dropna(how="all")
    out.insert(0, "n", n)
    return out


# ---------- Кварталы и срезы ----------

def quarters(df: pd.DataFrame) -> pd.DataFrame:
    """Непересекающиеся кварталы по 63 торговых дня и волатильность после каждого."""
    h = c.HORIZON
    ret = np.log(df["close"]).diff()
    q = pd.DataFrame({
        "date": df["date"],
        "ret": np.log(df["close"]).diff(h),
        "dxy_ret": np.log(df["dxy"]).diff(h),
        "vix": df["vix"],
        "vol_past": realized_vol(ret, h),
        "vol_next": realized_vol(ret, h).shift(-h),
    }).iloc[h::h].dropna().reset_index(drop=True)
    q["fell"] = q["ret"] < 0
    q["usd_up"] = q["dxy_ret"] > 0
    q["медь за квартал"] = np.where(q["fell"], "подешевела", "подорожала")
    q["доллар за квартал"] = np.where(q["usd_up"], "укрепился", "ослаб")
    q["прошлая волатильность"] = np.where(
        q["vol_past"] > q["vol_past"].median(), "выше медианы", "не выше медианы")
    q["VIX"] = np.where(q["vix"] > 20, "выше 20", "до 20")
    q["период"] = pd.cut(q["date"].dt.year, [1999, 2008, 2017, 2026],
                         labels=["2000–2008", "2009–2017", "2018–2026"]).astype(str)
    return q


SLICES = ["медь за квартал", "доллар за квартал", "прошлая волатильность", "VIX", "период"]


def slice_table(q: pd.DataFrame) -> pd.DataFrame:
    """Средняя волатильность следующего квартала по группам и доля кварталов выше 30%."""
    rows = []
    for col in SLICES:
        for name, g in q.groupby(col):
            rows.append({"срез": col, "группа": name, "n": len(g),
                         "средняя волатильность, %": g["vol_next"].mean() * 100,
                         "доля кварталов выше 30%, %": (g["vol_next"] > 0.30).mean() * 100})
    return pd.DataFrame(rows)


# ---------- Гипотезы ----------

def to_percent(log_diff):
    """Разность логарифмов -> разница в процентах."""
    return (np.exp(log_diff) - 1) * 100


def effect(q: pd.DataFrame, flag: str) -> dict:
    """Отношение волатильностей групп, %: регрессия с ошибками Ньюи–Уэста."""
    x = sm.add_constant(q[flag].astype(float))
    fit = sm.OLS(np.log(q["vol_next"]), x).fit(
        cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": True}, use_t=True)
    lo, hi = fit.conf_int(alpha=c.ALPHA).loc[flag]
    return {"n1": int(q[flag].sum()), "n2": int((~q[flag]).sum()),
            "effect": to_percent(fit.params[flag]), "lo": to_percent(lo), "hi": to_percent(hi),
            "p": fit.pvalues[flag], "resid": fit.resid}


def block_bootstrap(q: pd.DataFrame, flag: str, block: int = 4, n: int = 5000) -> tuple:
    """95% интервал эффекта по выборкам из блоков соседних кварталов."""
    rng = np.random.default_rng(c.RANDOM_STATE)
    y, g = np.log(q["vol_next"]).to_numpy(), q[flag].to_numpy()
    size = len(q)
    starts = rng.integers(0, size - block + 1, (n, int(np.ceil(size / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :size]
    diff = [y[i][g[i]].mean() - y[i][~g[i]].mean() for i in idx]
    return tuple(to_percent(np.percentile(diff, [2.5, 97.5])))


HYPOTHESES = {"H1": ("fell", "медь подешевела / подорожала"),
              "H2": ("usd_up", "доллар укрепился / ослаб")}


def hypothesis_table(q: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (flag, label) in HYPOTHESES.items():
        e = effect(q, flag)
        boot = block_bootstrap(q, flag)
        rows.append({"гипотеза": name, "группы": label, "n1": e["n1"], "n2": e["n2"],
                     "эффект, %": e["effect"], "ДИ от": e["lo"], "ДИ до": e["hi"], "p": e["p"],
                     "бутстреп от": boot[0], "бутстреп до": boot[1],
                     "автокорреляция остатков": e["resid"].autocorr(1),
                     "p Шапиро": stats.shapiro(e["resid"]).pvalue})
    out = pd.DataFrame(rows)
    out.insert(8, "p (Холм)", multipletests(out["p"], alpha=c.ALPHA, method="holm")[1])
    return out


def simpson_table(q: pd.DataFrame, flag: str = "fell") -> pd.DataFrame:
    """Сохраняется ли эффект H1 внутри сегментов."""
    rows = [{"сегмент": "все кварталы", **effect(q, flag)}]
    for col in ["прошлая волатильность", "VIX", "период"]:
        for name, g in q.groupby(col):
            rows.append({"сегмент": f"{col}: {name}", **effect(g, flag)})
    return pd.DataFrame(rows).drop(columns=["resid", "p"])


def build_tables(df: pd.DataFrame) -> dict:
    q = quarters(df)
    return {"cohorts_30d": cohort_table(df).reset_index(),
            "cohorts_month": cohort_table(df, "month").reset_index(),
            "slices": slice_table(q),
            "hypotheses": hypothesis_table(q),
            "simpson": simpson_table(q)}


def main() -> None:
    from src.plots import draw_all

    df = load()
    tables = build_tables(df)
    c.REPORTS.mkdir(exist_ok=True)
    for name, t in tables.items():
        t.to_csv(c.REPORTS / f"{name}.csv", index=False, encoding="utf-8-sig",
                 float_format="%.4f")
    draw_all(df, tables)
    for name in ["slices", "hypotheses", "simpson"]:
        print(f"\n{name}\n{tables[name].round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
