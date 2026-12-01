import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
REQUIRED_COLUMNS = (
    'name', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission',
    'owner', 'mileage', 'engine', 'max_power', 'torque', 'seats',
)
NUMBER = r'\d+(?:\.\d+)?'


@st.cache_resource
def load_model():
    with (ROOT / 'model.pickle').open('rb') as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return json.loads((ROOT / 'app_data.json').read_text(encoding='utf-8'))


def prepare_features(raw, medians, columns):
    missing = [column for column in REQUIRED_COLUMNS if column not in raw]
    if missing:
        raise ValueError(f'В CSV отсутствуют столбцы: {", ".join(missing)}.')
    if raw.empty:
        raise ValueError('В CSV нет строк с автомобилями.')

    frame = raw.loc[:, list(REQUIRED_COLUMNS)].copy()
    frame['name'] = frame['name'].astype('string').str.strip().str.lower().str.split().str[0]
    for column in ('fuel', 'seller_type', 'transmission', 'owner'):
        frame[column] = frame[column].astype('string').str.strip()
    for column in ('name', 'fuel', 'seller_type', 'transmission', 'owner'):
        if frame[column].fillna('').eq('').any():
            raise ValueError(f'Заполните пустые значения в столбце {column}.')
        frame[column] = frame[column].astype(object)

    for column in ('year', 'km_driven', 'seats'):
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    for column in ('mileage', 'engine', 'max_power'):
        number = frame[column].astype('string').str.extract(rf'^\s*({NUMBER})', expand=False)
        frame[column] = number.astype(float)

    torque = frame['torque'].astype('string').str.lower().str.replace(',', '', regex=False)
    in_kgm = torque.str.contains('kgm', na=False) & ~torque.str.contains('nm', na=False)
    value = torque.str.extract(rf'^\s*({NUMBER})', expand=False).astype(float)
    frame['torque'] = value.mask(in_kgm, value * 9.80665)
    rpm = torque.str.replace(r'\([^)]*\)', '', regex=True).str.extract(
        rf'^\s*{NUMBER}\s*(?:nm|kgm)?\s*(?:@|at|/)\s*(\d+)(?:\s*(?:-|~|\+/-)\s*(\d+))?'
    )
    frame['max_torque_rpm'] = rpm[1].fillna(rpm[0]).astype(float)
    if 'max_torque_rpm' in raw:
        supplied_rpm = pd.to_numeric(raw['max_torque_rpm'], errors='coerce')
        frame['max_torque_rpm'] = supplied_rpm.fillna(frame['max_torque_rpm'])

    frame = frame.replace([np.inf, -np.inf], np.nan).fillna(medians)
    frame[['engine', 'seats']] = frame[['engine', 'seats']].astype(int)
    frame['year_squared'] = (frame['year'] - 2000) ** 2
    positive_engine = frame['engine'].where(frame['engine'] > 0)
    frame['power_per_liter'] = frame['max_power'].div(positive_engine).mul(1000).fillna(0)
    return frame.loc[:, list(columns)]


def show_eda(records):
    data = pd.DataFrame.from_records(records)
    counts, edges = np.histogram(data['selling_price'], bins=25)
    histogram = pd.DataFrame({'Цена от': edges[:-1].astype(int), 'Автомобили': counts})
    st.subheader('Распределение цен')
    st.bar_chart(histogram, x='Цена от', y='Автомобили')
    st.subheader('Мощность и цена продажи')
    sample = data.sample(n=min(1200, len(data)), random_state=42)
    st.scatter_chart(sample, x='max_power', y='selling_price', color='transmission')
    st.caption('На диаграмме рассеяния показана выборка из обучающих данных.')
    st.subheader('Медианная цена по типу коробки')
    medians = data.groupby('transmission', as_index=False)['selling_price'].median()
    st.bar_chart(medians, x='transmission', y='selling_price')


def show_prediction(model, data):
    st.caption('Загрузи CSV с характеристиками автомобилей в формате исходных данных.')
    example = pd.DataFrame.from_records(data['example'], columns=REQUIRED_COLUMNS)
    st.download_button('Скачать пример CSV', example.to_csv(index=False).encode('utf-8'), 'cars_example.csv', 'text/csv')
    uploaded = st.file_uploader('CSV для прогноза', type='csv')
    if uploaded is None:
        return

    try:
        raw = pd.read_csv(uploaded, sep=None, engine='python', encoding='utf-8-sig')
        features = prepare_features(raw, data['medians'], model.feature_names_in_)
        predictions = model.predict(features)
    except (ValueError, UnicodeError) as error:
        st.error(f'Не удалось обработать CSV. {error}')
        return

    result = raw.assign(predicted_price=predictions.round(2))
    st.dataframe(result, hide_index=True)
    st.download_button('Скачать прогнозы', result.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')


def show_coefficients(model):
    names = model.named_steps['encoding'].get_feature_names_out()
    weights = pd.Series(model.named_steps['model'].coef_, index=names, name='Коэффициент')
    top = weights.loc[weights.abs().nlargest(15).index].sort_values()
    chart = top.rename_axis('Признак').reset_index()
    chart['Знак'] = np.where(chart['Коэффициент'] >= 0, 'Положительный', 'Отрицательный')
    st.caption('15 самых больших по модулю коэффициентов Ridge на стандартизованных признаках.')
    st.bar_chart(chart, x='Коэффициент', y='Признак', color='Знак', horizontal=True)
    st.dataframe(chart[['Признак', 'Коэффициент']], hide_index=True)


def main():
    st.set_page_config(page_title='Прогноз цены автомобиля', layout='wide')
    st.title('Прогноз цены автомобиля')
    model = load_model()
    data = load_data()
    prediction_tab, eda_tab, coefficients_tab = st.tabs(['Прогноз', 'Данные', 'Коэффициенты'])
    with prediction_tab:
        show_prediction(model, data)
    with eda_tab:
        show_eda(data['eda'])
    with coefficients_tab:
        show_coefficients(model)


if __name__ == '__main__':
    main()
