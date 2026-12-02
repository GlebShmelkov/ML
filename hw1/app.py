import joblib
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Оценка автомобиля", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "car_price_model.pkl")
    feature_names = joblib.load(ROOT / "model_features.pkl")
    if list(model.feature_names_in_) != list(feature_names):
        raise ValueError("Порядок признаков не совпадает с сохранённой моделью")
    return model, feature_names


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "train_examples.csv.gz")


data = load_data()
model, feature_names = load_model()
page = st.sidebar.radio("Раздел", ["Прогноз цены на основе модели", "Анализ данных EDA", "Коэффициенты обученной модели"])
st.title(page)

if page == "Прогноз цены на основе модели":
    st.write("Выбери автомобиль из обучающей выборки как шаблон и укажи его характеристики.")
    examples = data.drop_duplicates("name").sort_values("name").set_index("name")
    name = st.selectbox("Марка и модель", examples.index,
                        index=examples.index.get_loc("Maruti Swift Dzire VDI"))
    row = examples.loc[name]
    numeric = {
        "year": "Год выпуска", "km_driven": "Пробег, км",
        "engine": "Объём двигателя, см³", "max_power": "Мощность, bhp",
        "mileage": "Пробег на единицу топлива, км/л или км/кг",
        "torque": "Крутящий момент, Н·м", "max_torque_rpm": "Обороты при максимальном моменте, об/мин",
    }
    categories = {"fuel": "Топливо", "seller_type": "Тип продавца",
                  "transmission": "Коробка передач", "owner": "Владелец по счёту", "seats": "Число мест"}
    features = {"brand": row.brand, "car_model": row.car_model}
    with st.form("car"):
        left, right = st.columns(2)
        for key, label in numeric.items():
            integer = key in ("year", "engine", "km_driven")
            cast = int if integer else float
            features[key] = left.number_input(label, min_value=1886 if key == "year" else cast(0),
                value=cast(row[key]), step=1 if integer else 0.1, key=f"{name}/{key}")
        for key, label in categories.items():
            options = sorted(data[key].unique())
            features[key] = right.selectbox(label, options, index=options.index(row[key]), key=f"{name}/{key}")
        submitted = st.form_submit_button("Рассчитать цену", type="primary")
    if submitted:
        frame = pd.DataFrame([features], columns=feature_names)
        price = np.expm1(model.predict(frame)[0])
        if np.isfinite(price) and price > 0:
            st.metric("Прогноз цены", f"{price:,.0f} ₽".replace(",", " "))
        else:
            st.warning("Проверь значения характеристик: прогноз вне допустимого диапазона.")

elif page == "Анализ данных EDA":
    st.caption(f"Обучающая выборка после удаления дубликатов · {len(data):,} автомобилей".replace(",", " "))
    st.subheader("Распределение цен")
    use_log = st.checkbox("Показать логарифм цены")
    values = np.log1p(data.selling_price) if use_log else data.selling_price
    counts, edges = np.histogram(values, bins=45)
    hist = pd.DataFrame({"lo": edges[:-1], "hi": edges[1:], "count": counts})
    st.altair_chart(alt.Chart(hist).mark_bar(color="#288174").encode(
        x=alt.X("lo:Q", bin="binned", title="ln(1 + цена в рублях)" if use_log else "Цена, ₽"),
        x2="hi:Q", y=alt.Y("count:Q", title="Число автомобилей"),
        tooltip=[alt.Tooltip("count:Q", title="Автомобилей")]), width='stretch')
    labels = {
        "selling_price": "Цена, ₽", "year": "Год выпуска", "km_driven": "Пробег, км",
        "max_power": "Максимальная мощность, bhp", "engine": "Объём двигателя, см³",
        "torque": "Крутящий момент, Н·м",
    }
    relationships = {
        "Цена и характеристики": [
            ("max_power", "selling_price", "С ростом мощности цена обычно растёт всё быстрее. По форме облака точек зависимость напоминает квадратичную или экспоненциальную."),
            ("year", "selling_price", "У более новых машин цены обычно выше. Рост выглядит нелинейным, близким к квадратичному. У машин последних лет выпуска особенно велик разброс цен."),
            ("torque", "selling_price", "С ростом крутящего момента заметен крутой подъём цен. Отдельные автомобили выбиваются из общей картины."),
            ("km_driven", "selling_price", ""),
        ],
        "Связи между признаками": [
            ("max_power", "engine", "Более мощным двигателям обычно соответствует больший объём. Связь выглядит близкой к линейной."),
            ("engine", "torque", "С увеличением объёма двигателя крутящий момент обычно растёт. Зависимость напоминает линейную."),
            ("max_power", "torque", "С ростом максимальной мощности обычно увеличивается крутящий момент. Точки образуют примерно линейную зависимость."),
        ],
    }
    st.subheader("Зависимости")
    group = st.radio("Что сравнить", list(relationships), horizontal=True)
    pairs = {f"{labels[x]} → {labels[y]}": (x, y, note)
             for x, y, note in relationships[group]}
    selected = st.selectbox("Пара величин", list(pairs))
    x, y, observation = pairs[selected]
    points = data[[x, y, "name"]]
    chart = alt.Chart(alt.Data(values=points.to_dict("records"))).mark_circle(
        opacity=0.3, size=24, color="#356a95").encode(
            x=alt.X(x + ":Q", title=labels[x], scale=alt.Scale(zero=False),
                    axis=alt.Axis(format="d") if x == "year" else alt.Undefined),
            y=alt.Y(y + ":Q", title=labels[y]),
            tooltip=[alt.Tooltip("name:N", title="Автомобиль"),
                     alt.Tooltip(x + ":Q", title=labels[x]),
                     alt.Tooltip(y + ":Q", title=labels[y])])
    st.altair_chart(chart.interactive(), width="stretch")
    if observation:
        st.caption(observation)

else:
    st.write("Знак показывает направление вклада в прогноз логарифма цены. Числовые признаки стандартизованы, категории сравниваются с опорной категорией.")
    names = model.named_steps["preprocessor"].get_feature_names_out()
    weights = pd.Series(model.named_steps["model"].coef_, index=names)
    group = st.selectbox("Группа признаков", ["Все", "Числовые", "Полиномиальные", "Категории"])
    prefixes = {"Числовые": "num__", "Полиномиальные": "poly__", "Категории": "cat__"}
    if group in prefixes:
        weights = weights[weights.index.str.startswith(prefixes[group])]
    limit = st.selectbox("Сколько показать", [10, 20, 30, "Все"])
    order = weights.abs().sort_values(ascending=False).index
    if limit != "Все":
        order = order[:limit]
    table = weights.loc[order].rename_axis("feature").reset_index(name="weight")
    table["feature"] = table.feature.str.split("__", n=1).str[-1]
    st.altair_chart(alt.Chart(table).mark_bar().encode(
        y=alt.Y("feature:N", sort=table.feature.tolist(), title="Признак"),
        x=alt.X("weight:Q", title="Коэффициент Ridge в шкале ln(1 + цена в рублях)"),
        color=alt.condition("datum.weight >= 0", alt.value("#288174"), alt.value("#b46342")),
        tooltip=[alt.Tooltip("feature:N", title="Признак"), alt.Tooltip("weight:Q", title="Коэффициент", format=".4f")]).properties(
            height=max(160, len(table)*21)), width='stretch')
