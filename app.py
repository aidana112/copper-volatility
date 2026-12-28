"""Приложение: волатильность меди на следующий квартал и её влияние на решение.

Запуск: streamlit run app.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import config as c
from src.decision import threshold
from src.plots import BLUE, MUTED, ORANGE

st.set_page_config(page_title="Волатильность меди", layout="wide")

if not (c.REPORTS / "metrics.json").exists():
    st.error("Сначала выполните: python -m src.train")
    st.stop()


@st.cache_data
def load_results():
    metrics = json.loads((c.REPORTS / "metrics.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(c.REPORTS / "test_predictions.csv", parse_dates=["date"]).set_index("date")
    return metrics, preds


m, preds = load_results()
last = pd.Timestamp(m["last_date"])
dates = list(preds.index[::21]) + [last]


def pct(v):
    return f"{v * 100:.1f}%".replace(".", ",")


st.title("Какую волатильность меди закладывать на следующий квартал?")

with st.sidebar:
    st.header("Параметры")
    date = st.select_slider("Дата прогноза", dates, value=last,
                            format_func=lambda d: f"{d:%d.%m.%Y}")
    st.subheader("Проект (условный)")
    ratio = st.slider("Ценность проекта / вложения", 1.0, 5.0, 2.5, 0.1)
    r = st.slider("Безрисковая ставка, %", 1.0, 15.0, 5.0, 0.5) / 100
    delta = st.slider("Потери от ожидания, % в год", 1.0, 15.0, 4.0, 0.5) / 100

if date == last:
    rule, model, fact = m["last_rule"], m["last_model"], None
else:
    rule, model, fact = preds.loc[date, ["rule", "model", "fact"]]

a, b, d = st.columns(3)
a.metric("Правило: как за 63 дня", pct(rule))
b.metric("Модель", pct(model))
d.metric("Факт", "пока нет" if fact is None else pct(fact))
st.caption(f"Средняя ошибка на проверке с 2019 года: правило {pct(m['mae_rule'])}, "
           f"модель {pct(m['mae_model'])}. 95% интервал выигрыша модели: "
           f"от {pct(m['gain_ci'][0])} до {pct(m['gain_ci'][1])}, "
           "поэтому преимущество модели не доказано.")

st.subheader("Запускать сейчас или ждать?")
low, high = sorted([float(threshold(rule, r, delta)), float(threshold(model, r, delta))])
times = f"{ratio:.1f}".replace(".", ",")
span = f"{low:.2f}–{high:.2f}".replace(".", ",")
if ratio >= high:
    st.success(f"Запускать: ценность превышает вложения в {times} раза, порог {span}.")
elif ratio < low:
    st.info(f"Ждать: ценность превышает вложения в {times} раза, порог {span}.")
else:
    st.warning(f"Решение зависит от выбора волатильности: {times} попадает в пороги {span}.")

left, right = st.columns(2)
fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
grid = np.linspace(0.10, 0.60, 200)
ax.plot(grid * 100, threshold(grid, r, delta), color=BLUE, lw=2)
ax.axhline(ratio, color=MUTED, lw=1, ls="--")
for value, name, marker in [(rule, "правило", "s"), (model, "модель", "o")]:
    ax.plot(value * 100, threshold(value, r, delta), marker, color=ORANGE, ms=8, label=name)
ax.set(title="Порог запуска (пунктир: ваш проект)", xlabel="волатильность, % годовых",
       ylabel="ценность / вложения")
ax.legend(frameon=False)
left.pyplot(fig)

fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
ax.plot(preds.index, preds["fact"] * 100, color=MUTED, lw=1.2, label="факт")
ax.plot(preds.index, preds["model"] * 100, color=BLUE, lw=1.6, label="модель")
ax.plot(preds.index, preds["rule"] * 100, color=ORANGE, lw=1.2, label="правило")
ax.axvline(date, color=MUTED, lw=1, ls="--")
ax.set(title="Прогноз и факт на отложенном периоде", ylabel="% годовых", ylim=(0, None))
ax.legend(frameon=False)
right.pyplot(fig)
plt.close("all")

st.caption("Порог считается по формуле бессрочного опциона Макдональда и Зигеля. "
           "Волатильность ценности проекта принята равной волатильности меди: это упрощение, "
           "у реального рудника она обычно другая. Ставка, потери от ожидания и ценность "
           "проекта условные.")
