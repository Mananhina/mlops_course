from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure


def read_predictions(source):
    try:
        data = pd.read_csv(source, dtype={"prediction": "string"})
    except pd.errors.EmptyDataError:
        raise ValueError("CSV-файл пуст.")
    except (UnicodeError, pd.errors.ParserError) as error:
        raise ValueError(f"Не удалось прочитать CSV: {error}")
    
    if data.empty:
        st.warning("В таблице нет строк.")
    if "prediction" not in data.columns:
        raise ValueError("В CSV нужен столбец prediction")

    predictions = pd.to_numeric(data["prediction"], errors="coerce").astype(float)

    return predictions


st.set_page_config(page_title="Прогнозы цен Airbnb", layout="wide")
st.title("Прогнозы цен Airbnb")
st.caption("Загрузите новый CSV для сравнения или замените базовую выборку своим файлом.")

# сравниваем два варианта данных: базовая и новая выборка,
# для их загрузки две разные колонки с кнопками
reference_column, current_column = st.columns(2)
uploaded_files = {
    "Базовая выборка": reference_column.file_uploader("Базовая выборка", type="csv"),
    "Новая выборка": current_column.file_uploader("Новая выборка", type="csv"),
}

# читаем пример базовой выборки либо локально из /examples/reference_predictions.csv
# либо загружаем в приложении
samples = {}
if uploaded_files["Базовая выборка"] is None:
    reference_path = Path(__file__).parent / "examples" / "reference_predictions.csv"
    try:
        samples["Базовая выборка"] = read_predictions(reference_path)
    except FileNotFoundError:
        reference_column.warning("Файл примера отсутствует. Загрузите базовый CSV.")
    except ValueError as error:
        reference_column.error(f"Базовая выборка пуста. {error}")
    else:
        reference_column.caption("По умолчанию используется `/examples/reference_predictions.csv`.")

# загружаем соответсвующие выборки
for name, uploaded_file in uploaded_files.items():
    if uploaded_file is not None:
        uploaded_file.seek(0)
        try:
            samples[name] = read_predictions(uploaded_file)
        except ValueError as error:
            st.error(f"{name}. {error}")

# если ничего не считали останавливаем приложение
if not samples:
    st.stop()

# выводим размерности выборок
for column, (name, predictions) in zip(st.columns(len(samples)), samples.items()):
    column.metric(f"{name}, объявлений", len(predictions))

# выводим статистики по данным
statistics = pd.DataFrame({name: predictions.describe() for name, predictions in samples.items()})
statistics = statistics.rename(index={
    "mean": "Среднее",
    "std": "Стандартное отклонение",
    "min": "Минимум",
    "25%": "Квантиль 25%",
    "50%": "Медиана",
    "75%": "Квантиль 75%",
    "max": "Максимум",
}).drop(index="count")
st.dataframe(statistics.round(2))

# Сравнение распределений

# объявляем общие границы интервалов для сравнения долей выборок при разных базах
bins = np.histogram_bin_edges(pd.concat(samples.values()), bins=25)
weights = [np.full(len(predictions), 100 / len(predictions)) for predictions in samples.values()]

# здесь у цветов у меня локально есть цветные квадратики
# это не артефакты иишки, это расширение vscode :)
# возможно у вас их не будет
colors = {"Базовая выборка": "#247986", "Новая выборка": "#AF542F"}
chart_colors = [colors[name] for name in samples]

st.subheader("Распределение прогнозов")
histogram_figure = Figure(figsize=(8, 3.2), layout="constrained")
histogram_axis = histogram_figure.subplots()
histogram_axis.hist(
    list(samples.values()),
    bins=bins,
    weights=weights,
    label=list(samples),
    color=chart_colors,
    histtype="stepfilled",
    alpha=0.55,
)
histogram_axis.set_xlabel("Прогнозная цена")
histogram_axis.set_ylabel("Доля объявлений, %")
histogram_axis.set_axisbelow(True)
histogram_axis.grid(axis="y", alpha=0.25)
histogram_axis.legend(frameon=False)
st.pyplot(histogram_figure, alt="Распределение прогнозных цен Airbnb по интервалам")

st.subheader("Медиана и разброс прогнозов")
figure = Figure(figsize=(8, 2.4), layout="constrained")
axis = figure.subplots()
boxes = axis.boxplot(
    list(samples.values()),
    tick_labels=list(samples),
    orientation="horizontal",
    patch_artist=True,
    medianprops={"color": "#253247", "linewidth": 1.6},
)
for box, color in zip(boxes["boxes"], chart_colors):
    box.set_facecolor(color)
    box.set_alpha(0.5)
axis.set_xlabel("Прогнозная цена")
axis.set_axisbelow(True)
axis.grid(axis="x", alpha=0.25)
st.pyplot(figure, alt="Сравнение медиан и разброса прогнозных цен")
