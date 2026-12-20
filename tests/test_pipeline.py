import pickle

import numpy as np

from train import CAT_COLS, NUM_COLS

# проверяем работу пайплайна

def test_pipeline_transforms_and_predicts(airbnb_data, trained_pipeline):
    # проверяем корректность работы предобработки:
    # заполнения пропусков числовых и категориальных признаков

    sample = airbnb_data.loc[[0, 2], NUM_COLS + CAT_COLS].copy()
    sample["bathrooms"] = [np.nan, 10.0]
    sample["neighbourhood_cleansed"] = [None, "Unknown neighbourhood"]

    preprocessor = trained_pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(sample)
    columns = preprocessor.get_feature_names_out().tolist()

    # медиана bathrooms на обучающих данных равна 2.0
    bathrooms_column = columns.index("num__bathrooms")
    # проверяем заполнение медианой
    np.testing.assert_allclose(transformed[:, bathrooms_column], [2.0, 10.0])

    camden_column = columns.index("cat__neighbourhood_cleansed_Camden")
    neighbourhood_columns = [name.startswith("cat__neighbourhood_cleansed_") for name in columns]
    # проверяем корректное заполнение самым популярным районом
    # после ohe равен 1
    assert transformed[0, camden_column] == 1.0
    # проверяем корректную обработку неизвестного района
    assert (transformed[1, neighbourhood_columns] == 0).all()

    # проверка количества предсказаний
    predictions = trained_pipeline.predict(sample)
    assert predictions.shape == (len(sample),)


# проверяем, что после загрузки пйплайн выдает те же результаты
def test_pipeline_predictions_after_pickle_roundtrip(airbnb_data, trained_pipeline, model_path):
    sample = airbnb_data.loc[[0, 1], NUM_COLS + CAT_COLS]
    with model_path.open("rb") as file:
        restored = pickle.load(file)

    np.testing.assert_allclose(restored.predict(sample), trained_pipeline.predict(sample))
