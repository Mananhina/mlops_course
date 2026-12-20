from io import BytesIO
from unittest.mock import Mock

import pandas as pd

from train import read_data

# проверяем, что read_data() берет настройки из нужных переменных окружения,
# запрашивает нужный объект и правильно читает его как CSV

def test_read_data_loads_csv_from_s3(airbnb_data, monkeypatch):
    endpoint = "https://s3.example.test"
    bucket = "test-bucket"
    key = "prepared/train.csv"
    monkeypatch.setenv("S3_ENDPOINT_URL", endpoint)
    monkeypatch.setenv("S3_BUCKET", bucket)
    monkeypatch.setenv("S3_KEY", key)

    # ответ мок-клиента собираем побайтово
    body = BytesIO(airbnb_data.to_csv(index=False).encode("utf-8"))

    # вместо настоящего s3 клиента используем mock, чтобы не обращаться к серверу
    s3 = Mock()
    s3.get_object.return_value = {"Body": body}
    client = Mock(return_value=s3)
    monkeypatch.setattr("train.boto3.client", client)

    loaded = read_data()

    # проверяем, что клиент создан с нужжным эндпоинтом
    client.assert_called_once_with("s3", endpoint_url=endpoint)
    # проверяем, что вызван с нужным бакетом и ключом
    s3.get_object.assert_called_once_with(Bucket=bucket, Key=key)
    # проверяем что считана идентичная таблица, здесь используемм тест из пандаса
    pd.testing.assert_frame_equal(loaded, airbnb_data)
