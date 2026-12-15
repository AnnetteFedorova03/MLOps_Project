import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import app, ml_models
from tests.test_pipeline import build_test_pipeline


@pytest.fixture
def client():
    train_sample = pd.DataFrame(
        {
            "latitude": [51.51, 51.52, 51.49, 51.53],
            "longitude": [-0.19, -0.10, -0.12, -0.08],
            "accommodates": list((2, 4, 1, 6)),
            "bathrooms": [1.0, 1.5, 1.0, 2.0],
            "bedrooms": [1.0, 2.0, 1.0, 3.0],
            "beds": [1.0, 2.0, 1.0, 4.0],
            "minimum_nights": [2.0, 3.0, 1.0, 2.0],
            "neighbourhood_cleansed": ["Westminster", "Camden", "Croydon", "Hackney"],
            "property_type": [
                "Entire rental unit",
                "Entire condo",
                "Private room in rental unit",
                "Entire home"
            ],
            "room_type": [
                "Entire home/apt",
                "Entire home/apt",
                "Private room",
                "Entire home/apt"
            ],
            "snapshot_month": list((3, 3, 6, 9)),
            "snapshot_dayofweek": list((1, 4, 2, 5))})
    target_sample = pd.Series([200.0, 250.0, 80.0, 320.0])

    dummy_pipeline = build_test_pipeline()
    dummy_pipeline.fit(train_sample, target_sample)

    ml_models["pipeline"] = dummy_pipeline
    yield TestClient(app)
    ml_models.clear()


def test_health_endpoint(client):
    """Тест эндпоинта GET /health."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_endpoint_valid(client):
    """Тест эндпоинта POST /predict с корректными входными признаками."""
    payload = {
        "latitude": 51.5111,
        "longitude": -0.19825,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 4.0,
        "neighbourhood_cleansed": "Kensington and Chelsea",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
        "snapshot_month": 9,
        "snapshot_dayofweek": 3}

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    body = response.json()
    assert "predicted_price" in body
    assert isinstance(body["predicted_price"], float)
    assert body["predicted_price"] > 0


def test_predict_endpoint_invalid_payload(client):
    """Тест POST /predict при отсутствии обязательных полей."""
    incomplete_payload = {
        "latitude": 51.5111,
        "accommodates": 2}

    response = client.post("/predict", json=incomplete_payload)
    assert response.status_code == 422