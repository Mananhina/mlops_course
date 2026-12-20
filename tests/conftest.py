import pickle

import pandas as pd
import pytest

from train import build_pipeline

# фикстуры для загрузки данных и пайплайна

@pytest.fixture
def airbnb_data():
    # создадим небольший пример тестовых данных
    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5, 6],
        "latitude": [51.54, 51.55, 51.53, 51.52, 51.56, 51.51],
        "longitude": [-0.15, -0.14, -0.13, -0.12, -0.11, -0.10],
        "accommodates": [2, 2, 3, 4, 2, 4],
        "bathrooms": [1.0, None, 2.0, 2.0, 3.0, 4.0],
        "bedrooms": [1, 1, 2, 2, 1, 3],
        "beds": [1, 1, 2, 3, 1, 4],
        "minimum_nights": [1, 2, 1, 3, 2, 1],
        "neighbourhood_cleansed": ["Camden", "Camden", "Islington", "Islington", "Camden", None],
        "property_type": ["Apartment", "Apartment", "House", "House", "Apartment", "House"],
        "room_type": ["Private room", "Entire home/apt", "Entire home/apt", "Entire home/apt", "Private room", "Entire home/apt"],
        "price": [80.0, 105.0, 140.0, 185.0, 93.0, 220.0],
    })


@pytest.fixture
def trained_pipeline(airbnb_data):
    # создаем экземпляр пайплайна
    # гиперпараметры возьмем отличные от дефолтной версии
    pipeline = build_pipeline().set_params(
        model__n_estimators=5,
        model__min_samples_leaf=1,
        model__n_jobs=1,
    )
    return pipeline.fit(airbnb_data.drop(columns="price"), airbnb_data["price"])


@pytest.fixture
def model_path(trained_pipeline, tmp_path):
    # создаем временный файл модели
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(trained_pipeline, file)
    return path
