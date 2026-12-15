import io
import pickle
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from train import read_s3_csv


@pytest.fixture
def sample_raw_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "listing_id": list(range(101, 107)),
            "snapshot_date": [
                "2026-03-15",
                "2026-03-20",
                "2026-06-10",
                "2026-06-18",
                "2026-09-05",
                "2026-09-12"
            ],
            "latitude": [51.51, 51.52, 51.49, 51.53, 51.50, 51.48],
            "longitude": [-0.19, -0.10, -0.12, -0.08, -0.15, -0.21],
            "accommodates": list((2, 4, 1, 6, 2, 2)),
            "bathrooms": [1.0, 1.5, 1.0, 2.0, 1.0, 1.0],
            "bedrooms": [1.0, 2.0, np.nan, 3.0, 1.0, 1.0],
            "beds": [1.0, 2.0, 1.0, 4.0, 2.0, 1.0],
            "minimum_nights": [2.0, 3.0, 1.0, 2.0, 4.0, 1.0],
            "neighbourhood_cleansed": [
                "Westminster",
                "Camden",
                "Croydon",
                "Hackney",
                "Westminster",
                "Newham"
            ],
            "property_type": [
                "Entire rental unit",
                "Entire condo",
                "Private room in rental unit",
                "Entire home",
                "Entire rental unit",
                "Private room in home"
            ],
            "room_type": [
                "Entire home/apt",
                "Entire home/apt",
                "Private room",
                "Entire home/apt",
                "Entire home/apt",
                "Private room"
            ],
            "price": [200.0, 250.0, 80.0, 320.0, 190.0, 95.0]})


def build_test_pipeline() -> Pipeline:
    num_features = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
        "snapshot_month",
        "snapshot_dayofweek"]
    cat_features = ["neighbourhood_cleansed", "property_type", "room_type"]

    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())])
    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_features),
            ("cat", cat_transformer, cat_features)])
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=10, random_state=42))])


def prepare_features(raw_df: pd.DataFrame):
    cleaned = raw_df.dropna(subset=["price"]).copy()
    cleaned["snapshot_date"] = pd.to_datetime(cleaned["snapshot_date"])
    cleaned["snapshot_month"] = cleaned["snapshot_date"].dt.month
    cleaned["snapshot_dayofweek"] = cleaned["snapshot_date"].dt.dayofweek

    drop_cols = ["price", "listing_id", "snapshot_date"]
    X = cleaned.drop(columns=drop_cols)
    y = cleaned["price"]
    return X, y


def test_read_s3_csv_with_mock_and_prepare(sample_raw_data):
    """Тест чтения CSV через mock-объект S3 и подготовки признаков."""
    csv_buffer = io.BytesIO(sample_raw_data.to_csv(index=False).encode("utf-8"))
    mock_s3 = MagicMock()
    mock_s3.get_object.return_value = {"Body": csv_buffer}

    loaded_df = read_s3_csv(mock_s3, bucket="fake-bucket", key="fake-key.csv")

    mock_s3.get_object.assert_called_once_with(Bucket="fake-bucket", Key="fake-key.csv")
    assert loaded_df.shape == sample_raw_data.shape

    X, y = prepare_features(loaded_df)
    assert "snapshot_month" in X.columns
    assert "snapshot_dayofweek" in X.columns
    assert "price" not in X.columns
    assert len(X) == len(y) == 6


def test_pipeline_transform_and_predictions_count(sample_raw_data):
    """Тест преобразования признаков (включая пропуски) и количества предсказаний Pipeline."""
    X, y = prepare_features(sample_raw_data)
    pipeline = build_test_pipeline()

    pipeline.fit(X, y)
    preds = pipeline.predict(X)

    assert len(preds) == len(X)
    assert not np.isnan(preds).any()


def test_pipeline_save_and_load_consistency(sample_raw_data, tmp_path):
    """Тест сохранения/загрузки Pipeline с полным совпадением предсказаний."""
    X, y = prepare_features(sample_raw_data)
    pipeline = build_test_pipeline()
    pipeline.fit(X, y)

    preds_before = pipeline.predict(X)

    model_file = tmp_path / "model.pkl"
    with model_file.open("wb") as file:
        pickle.dump(pipeline, file)

    with model_file.open("rb") as file:
        loaded_pipeline = pickle.load(file)

    preds_after = loaded_pipeline.predict(X)

    assert np.allclose(preds_before, preds_after)