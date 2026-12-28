"""Рисунки для отчёта. Файлы сохраняются в reports/figures."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from src import config as c

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
DIVERGING = LinearSegmentedColormap.from_list("d", [ORANGE, "#efefef", BLUE])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "text.color": INK,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "axes.titlelocation": "left",
})


def plot_price(df):
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    ax.plot(df["date"], df["close"], color=BLUE, lw=1.3)
    ax.set(title="Цена меди COMEX", ylabel="долл. за фунт", ylim=(0, None))
    return fig


def plot_vol(df):
    from src.analysis import realized_vol
    vol = realized_vol(np.log(df["close"]).diff(), c.HORIZON) * 100
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    ax.plot(df["date"], vol, color=BLUE, lw=1.3)
    ax.axhline(vol.median(), color=MUTED, lw=1, ls="--")
    ax.set(title=f"Волатильность меди за 63 торговых дня (пунктир: медиана {vol.median():.1f}%)",
           ylabel="% годовых", ylim=(0, None))
    return fig


def plot_cohorts(table):
    t = table.set_index("cohort")
    m = t.drop(columns="n")
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    ax.imshow(np.ma.masked_invalid(m), cmap=DIVERGING, vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(m.to_numpy(dtype=float)):
        for j, v in enumerate(row):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(m.shape[1]), m.columns)
    ax.set_yticks(range(len(m)), [f"{y} (n={n})" for y, n in t["n"].items()])
    ax.set(title="Доля входов, у которых цена не ниже цены входа, %",
           xlabel="номер 30-дневного окна после входа", ylabel="год входа")
    ax.grid(False)
    return fig


def plot_slices(s):
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    y, labels, pos = 0, [], []
    for _, g in s.groupby("срез", sort=False):
        for _, r in g.iterrows():
            v = r["средняя волатильность, %"]
            ax.barh(y, v, height=0.65, color=BLUE)
            ax.text(v + 0.3, y, f"{v:.1f}  (n={r['n']})", va="center", fontsize=9)
            labels.append(f"{r['срез']}: {r['группа']}")
            pos.append(y)
            y += 1
        y += 0.6
    ax.set_yticks(pos, labels)
    ax.invert_yaxis()
    ax.set(title="Средняя волатильность в следующем квартале, % годовых",
           xlim=(0, s["средняя волатильность, %"].max() * 1.2))
    ax.grid(axis="y", visible=False)
    return fig


def plot_simpson(t):
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    y = np.arange(len(t))
    ax.hlines(y, t["lo"], t["hi"], color=BLUE, lw=2)
    ax.plot(t["effect"], y, "o", color=BLUE, ms=8)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, [f"{s} (n={a}+{b})" for s, a, b in zip(t["сегмент"], t["n1"], t["n2"])])
    ax.invert_yaxis()
    ax.set(title="Волатильность: после падения меди против роста",
           xlabel="разница, % (точка) и 95% доверительный интервал (линия)")
    ax.grid(axis="y", visible=False)
    return fig


def draw_all(df, tables):
    c.FIGURES.mkdir(parents=True, exist_ok=True)
    figures = {"01_price": plot_price(df), "02_volatility": plot_vol(df),
               "03_cohorts": plot_cohorts(tables["cohorts_30d"]),
               "04_slices": plot_slices(tables["slices"]),
               "05_simpson": plot_simpson(tables["simpson"])}
    for name, fig in figures.items():
        fig.savefig(c.FIGURES / f"{name}.png")
        plt.close(fig)


def plot_forecast(p):
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    ax.plot(p.index, p["fact"] * 100, color=MUTED, lw=1.2, label="факт")
    ax.plot(p.index, p["model"] * 100, color=BLUE, lw=1.6, label="модель")
    ax.plot(p.index, p["rule"] * 100, color=ORANGE, lw=1.2, label="правило")
    ax.set(title="Прогноз и факт на отложенном периоде", ylabel="% годовых", ylim=(0, None))
    ax.legend(frameon=False)
    return fig


def plot_errors(t):
    t = t[t["срез"] == "год"]
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    x = np.arange(len(t))
    for shift, col, color, name in [(-0.2, "MAE правила", ORANGE, "правило"),
                                    (0.2, "MAE модели", BLUE, "модель")]:
        bars = ax.bar(x + shift, t[col] * 100, width=0.37, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(x, t["группа"])
    ax.set(title="Средняя ошибка по годам", ylabel="процентных пунктов")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False)
    return fig


def plot_importance(t):
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    ax.barh(t["признак"], t["рост MAE"] * 100, xerr=t["разброс"] * 100, color=BLUE,
            height=0.65, error_kw={"ecolor": MUTED})
    ax.axvline(0, color=MUTED, lw=1)
    ax.invert_yaxis()
    ax.set(title="Насколько растёт ошибка, если перемешать признак",
           xlabel="процентных пунктов")
    ax.grid(axis="y", visible=False)
    return fig


def draw_models(p, errors, importance):
    c.FIGURES.mkdir(parents=True, exist_ok=True)
    figures = {"06_forecast": plot_forecast(p), "07_errors": plot_errors(errors),
               "08_importance": plot_importance(importance)}
    for name, fig in figures.items():
        fig.savefig(c.FIGURES / f"{name}.png")
        plt.close(fig)
