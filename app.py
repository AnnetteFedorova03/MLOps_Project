import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/app/models"))
MODEL_PATH = MODEL_DIR / "model.pkl"

ml_models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Файл модели не найден по пути: {MODEL_PATH}")
    with MODEL_PATH.open("rb") as file:
        ml_models["pipeline"] = pickle.load(file)
    print(f"Модель успешно загружена из {MODEL_PATH}")
    yield
    ml_models.clear()


app = FastAPI(title="Rental Price Prediction API", lifespan=lifespan)


class ListingFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str
    snapshot_month: int
    snapshot_dayofweek: int


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": "pipeline" in ml_models}


@app.post("/predict")
def predict(features: ListingFeatures):
    pipeline = ml_models.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    input_df = pd.DataFrame([features.model_dump()])
    prediction = pipeline.predict(input_df)[0]

    return {"predicted_price": round(float(prediction), 2)}