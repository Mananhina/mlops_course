"""ПЕРЕНОСИМ ВСЁ ОБУЧЕНИЕ ИЗ 02_pipeline.ipynb"""

from pathlib import Path

import os
import boto3
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import pickle


# Выносим выбранные числовые и категориальные колонки,
# колонки с датой и id объявления не включаем

NUM_COLS = ['latitude', 'longitude', 'accommodates', 'bathrooms',
            'bedrooms', 'beds', 'minimum_nights']
CAT_COLS = ['neighbourhood_cleansed', 'property_type', 'room_type']


def read_data():
    """Функция подключения к S3 по переменным окрежения и чтение данных"""

    # теперь не прописываем KEY_ID, ACCESS_KEY и т.д., так как
    # boto3 будет сам их брать в переменных окржения и у них стандартные имена
    # устанавливаем соединение
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"]
    )
    # название бакета и ключа все равно читаем
    response = s3.get_object(
        Bucket=os.environ["S3_BUCKET"],
        Key=os.environ["S3_KEY"]
    )
    with response["Body"] as body:
            return pd.read_csv(body)


def build_pipeline():
    """Функция создания пайплайна предобработки данных и модели предсказания"""

    num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, NUM_COLS),
        ('cat', cat_pipeline, CAT_COLS),
    ])
    model = RandomForestRegressor(
        n_estimators=100,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
    pipeline = Pipeline([
         ('preprocessor', preprocessor),
         ('model', model),
    ])
    return pipeline


def metrics(y_true, y_pred):
    """Функция подсчета основных метрик модели регрессии"""
    res = {
         'MAE': mean_absolute_error(y_true, y_pred),
         'RMSE': mean_squared_error(y_true, y_pred) ** 0.5,
         'R2': r2_score(y_true, y_pred),
    }
    return res


def main():
    """Основная функция чтения данных+создания и обучения пайплайна"""
    # читаем данные из S3
    df = read_data()
    print(f"INFO: данные прочитаны, размер = {df.shape}")

    # разделим данные на train и test
    X = df.drop(columns=['price'])
    y = df['price']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )

    # обучим пайплайн
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("INFO: пайплайн обучен")

    # сделаем предсказание и выведем метрики
    pred = pipeline.predict(X_test)
    scores = metrics(y_test, pred)
    print("INFO: метрики качества обучения:")
    for key, value in scores.items():
        print(f"\t{key}: {value:.3f}")

    # читаем путь для сохранения модели
    model_path = Path(os.environ["MODEL_PATH"])
    # если в пути есть подпапки - создаем их
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open('wb') as f:
        pickle.dump(pipeline, f)
    print(f"INFO: модель сохранена по пути {model_path}")


if __name__ == '__main__':
    main()