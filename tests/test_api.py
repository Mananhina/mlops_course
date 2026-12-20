import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app

# фикстура данных для проверки запросов
@pytest.fixture
def listing_payload():
    return {
        "latitude": 51.54,
        "longitude": -0.15,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 1.0,
        "neighbourhood_cleansed": "Camden",
        "property_type": "Apartment",
        "room_type": "Private room",
    }

# фикстура клиента
@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    # запускаем lifespan и загружаем временную модель
    with TestClient(app) as test_client:
        yield test_client

# проверяем успешный запрос к post/predict
def test_predict_returns_pipeline_price(client, listing_payload, trained_pipeline):
    expected_price = trained_pipeline.predict(pd.DataFrame([listing_payload]))[0]
    response = client.post("/predict", json=listing_payload)

    assert response.status_code == 200
    assert response.json() == {"price": pytest.approx(expected_price)}

# проверяем валидацию входящих данных
def test_predict_rejects_zero_accommodates(client, listing_payload):
    # укажем мест для размещения 0
    response = client.post("/predict", json={**listing_payload, "accommodates": 0})

    assert response.status_code == 422
