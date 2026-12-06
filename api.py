import os
import pickle
from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

# выделяе признаки, с которыми работает модель
FEATURES = [
    'latitude', 'longitude', 'accommodates', 'bathrooms',
    'bedrooms', 'beds', 'minimum_nights',
    'neighbourhood_cleansed', 'property_type', 'room_type',
]

# класс входных данных в пайплайн
class AirbnbInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: FiniteFloat | None = Field(default=None, ge=0)
    bedrooms: FiniteFloat | None = Field(default=None, ge=0)
    beds: FiniteFloat | None = Field(default=None, ge=0)
    minimum_nights: FiniteFloat | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)

class PredictionOutput(BaseModel):
    price: FiniteFloat

# DataFrame сохраняет названия и порядок признаков.
def to_frame(rows):
    return pd.DataFrame(rows, columns=FEATURES)

# загружаем модель
@asynccontextmanager
async def lifespan(app: FastAPI):
    # читаем модель из volume, в котором и сохраняли ее
    model_path = Path(os.environ["MODEL_PATH"])
    with model_path.open("rb") as file:
        app.state.model = pickle.load(file)
    print("Пайплайн загружен")
    yield
    app.state.model = None


# Запускаем сервер
app = FastAPI(title='Airbnb price prediction', lifespan=lifespan)

# Заведем два состояния сервера
# первое состояние - модель доступна и готова
@app.get('/health')
def health():
    return {"status": "alive"}

# второе состояние - сервер запущен, модель может быть готова / может быть не готова
@app.get('/ready')
def ready():
    if app.state.model is None:
        raise HTTPException(status_code=503, detail='Model unavailable')
    return {'status': 'ready'}

# функция предсказания через post-запрос
@app.post('/predict', response_model=PredictionOutput)
def predict(item: AirbnbInput):
    ready()
    frame = to_frame([item.model_dump()])
    value = app.state.model.predict(frame)[0]
    return {'price': float(value)}
