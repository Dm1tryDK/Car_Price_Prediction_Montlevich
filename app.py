import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

st.set_page_config(
    page_title='Car Price Prediction',
    layout='wide'
)

st.title('Прогнозирование стоимости автомобилей')
st.caption('ML Homework №1 | Montlevich')


@st.cache_data
def load_data():
    return pd.read_csv('eda_data.csv')

df = load_data()

@st.cache_resource
def load_model():
    with open('model.pickle', 'rb') as file:
        return pickle.load(file)

model_data = load_model()

def predict_price(car):
    cat_cols = model_data['cat_cols']

    encoded = model_data['encoder'].transform(car[cat_cols])
    car_encoded = car.drop(columns=cat_cols).join(encoded)
    car_encoded = car_encoded[model_data['encoded_columns']]

    return model_data['model'].predict(car_encoded)

page = st.sidebar.radio(
    'Разделы приложения',
    ['Анализ данных', 'Прогнозирование стоимости', 'Коэффициенты модели']
)

if page == 'Анализ данных':
    st.header('Исследовательский анализ данных')

    st.write('Количество наблюдений:', df.shape[0])
    st.write('Количество признаков:', df.shape[1] - 1)

    st.dataframe(df.head(10))

    st.subheader('Распределение числовых признаков')

    numeric_cols = df.select_dtypes(include='number').columns.tolist()

    feature = st.selectbox('Выберите признак', numeric_cols)
    bins = st.slider('Количество интервалов', 10, 100, 30)

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(df[feature], bins=bins, ax=ax)
    ax.set_xlabel(feature)
    ax.set_ylabel('Количество автомобилей')
    st.pyplot(fig)
    plt.close(fig)
    
    
    st.subheader('Зависимость стоимости от характеристик')

    feature_x = st.selectbox(
        'Выберите характеристику',
        [col for col in numeric_cols if col != 'selling_price']
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.scatterplot(data=df, x=feature_x, y='selling_price',
                    alpha=0.5, ax=ax)
    st.pyplot(fig)
    plt.close(fig)
    
    
    st.subheader('Стоимость по категориям')

    category = st.selectbox(
        'Выберите категориальный признак',
        ['fuel', 'seller_type', 'transmission', 'owner', 'seats']
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.boxplot(data=df, x=category, y='selling_price', ax=ax)
    plt.xticks(rotation=15)
    st.pyplot(fig)
    plt.close(fig)
    

    
    st.subheader('Корреляционная матрица')

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(
        df[numeric_cols].corr(),
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        vmin=-1,
        vmax=1,
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)

elif page == 'Прогнозирование стоимости':
    st.header('Прогнозирование стоимости автомобиля')

    categories = dict(zip(
        model_data['cat_cols'],
        model_data['encoder'].categories_
    ))

    with st.form('prediction_form'):
        col1, col2 = st.columns(2)

        with col1:
            year = st.number_input('Год выпуска', 1990, 2026, 2015)
            km_driven = st.number_input('Пробег, км', min_value=0, value=50000)
            mileage = st.number_input('Экономичность топлива', min_value=0.0, value=20.0)
            engine = st.number_input('Объём двигателя, см³', min_value=1, value=1200)
            max_power = st.number_input('Мощность двигателя, л.с.', min_value=1.0, value=100.0)

        with col2:
            fuel = st.selectbox('Тип топлива', categories['fuel'])
            seller_type = st.selectbox('Тип продавца', categories['seller_type'])
            transmission = st.selectbox('Коробка передач', categories['transmission'])
            owner = st.selectbox('Количество владельцев', categories['owner'])
            seats = st.selectbox('Количество мест', categories['seats'])

        submitted = st.form_submit_button('Рассчитать стоимость')

    if submitted:
        car = pd.DataFrame({
            'year': [year],
            'km_driven': [km_driven],
            'mileage': [mileage],
            'engine': [engine],
            'max_power': [max_power],
            'fuel': [fuel],
            'seller_type': [seller_type],
            'transmission': [transmission],
            'owner': [owner],
            'seats': [seats]
        })

        prediction = predict_price(car)[0]

        if prediction > 0:
            st.metric('Прогнозируемая стоимость', f'{prediction:,.2f}')
        else:
            st.warning('Модель не смогла дать реалистичную оценку стоимости.')


elif page == 'Коэффициенты модели':
    st.header('Анализ коэффициентов модели')

    ridge = model_data['model'].named_steps['ridge']

    coef = pd.Series(
        ridge.coef_,
        index=model_data['encoded_columns']
    )

    coef = coef.sort_values(key=abs, ascending=False)

    n = st.slider('Количество признаков', 1, len(coef), len(coef))
    coef_plot = coef.head(n).sort_values()

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = np.where(coef_plot > 0, 'steelblue', 'indianred')

    coef_plot.plot(kind='barh', color=colors, ax=ax)

    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Коэффициент регрессии')
    ax.set_ylabel('Признак')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(coef.to_frame('Коэффициент').round(2))
    
    st.write(
        'Положительные коэффициенты соответствуют увеличению '
        'прогнозируемой стоимости, отрицательные — уменьшению '
        'при прочих равных условиях.'
    )

    st.caption(
        'Коэффициенты рассчитаны для стандартизированных признаков. '
        'Их абсолютные значения позволяют сравнивать влияние '
        'признаков на прогноз модели.'
    )
    
    
    col1, col2, col3 = st.columns(3)

    col1.metric('R^2 на test', '0.6029')
    col2.metric('Бизнес-метрика', '26.9%')
    col3.metric('Alpha', ridge.alpha)