import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


def get_s3_client():
  endpoint_url = os.getenv(
      "S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
  region_name = os.getenv("S3_REGION_NAME", "ru-central1")
  access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
  secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")

  if not access_key_id or not secret_access_key:
    raise ValueError(
        "Не заданы AWS_ACCESS_KEY_ID или AWS_SECRET_ACCESS_KEY в переменных окружения.")

  return boto3.client(
      "s3",
      endpoint_url=endpoint_url,
      aws_access_key_id=access_key_id,
      aws_secret_access_key=secret_access_key,
      region_name=region_name)


def read_s3_csv(s3_client, bucket: str, key: str) -> pd.DataFrame:
  response = s3_client.get_object(Bucket=bucket, Key=key)
  return pd.read_csv(response["Body"])


def main():
  s3_bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
  s3_key = os.getenv("S3_KEY", "prepared/listings.csv")
  model_dir = Path(os.getenv("MODEL_DIR", "/app/models"))

  print("Подключение к S3 и загрузка данных...")
  s3_client = get_s3_client()
  raw_data = read_s3_csv(s3_client, s3_bucket, s3_key)
  print(f"Данные успешно загружены. Размер таблицы: {raw_data.shape}")

  cleaned_data = raw_data.dropna(subset=["price"]).copy()
  cleaned_data["snapshot_date"] = pd.to_datetime(cleaned_data["snapshot_date"])
  cleaned_data["snapshot_month"] = cleaned_data["snapshot_date"].dt.month
  cleaned_data["snapshot_dayofweek"] = cleaned_data["snapshot_date"].dt.dayofweek

  year_month = cleaned_data["snapshot_date"].dt.to_period("M")

  train_data = cleaned_data[year_month == "2026-03"]
  val_data = cleaned_data[year_month == "2026-06"]
  test_data = cleaned_data[year_month == "2026-09"]

  drop_cols = ["price", "listing_id", "snapshot_date"]

  X_train, y_train = train_data.drop(columns=drop_cols), train_data["price"]
  X_val, y_val = val_data.drop(columns=drop_cols), val_data["price"]
  X_test, y_test = test_data.drop(columns=drop_cols), test_data["price"]

  print("Размеры выборок (train / val / test):" f" {X_train.shape[0]} / {X_val.shape[0]} / {X_test.shape[0]}")

  num_features = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights", "snapshot_month", "snapshot_dayofweek",]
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

  candidates = {
      "ridge": Pipeline(steps=[
          ("preprocessor", clone(preprocessor)),
          ("regressor", Ridge(alpha=1.0))]),
      "decision_tree": Pipeline(steps=[
          ("preprocessor", clone(preprocessor)),
          ("regressor", DecisionTreeRegressor(max_depth=10, random_state=42))]),
      "random_forest": Pipeline(steps=[
          ("preprocessor", clone(preprocessor)),
          ("regressor", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))])}

  val_results = []
  for name, pipe in candidates.items():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_val)
    val_results.append({
        "model": name,
        "MAE": mean_absolute_error(y_val, preds),
        "RMSE": root_mean_squared_error(y_val, preds),
        "R2": r2_score(y_val, preds)})

  results_table = pd.DataFrame(val_results).sort_values(by="R2", ascending=False)
  print("\nРезультаты валидации:")
  print(results_table.round(4).to_string(index=False))

  best_model_name = results_table.iloc[0]["model"]
  best_candidate = candidates[best_model_name]
  print(f"\nВыбрана лучшая модель: {best_model_name}")

  final_pipeline = Pipeline(
      steps=[
          ("preprocessor", clone(best_candidate.named_steps["preprocessor"])),
          ("regressor", clone(best_candidate.named_steps["regressor"]))])

  final_pipeline.fit(X_train, y_train)
  test_preds = final_pipeline.predict(X_test)

  print(f"\nИтоговые метрики ({best_model_name}) на test:")
  print(f"MAE: {mean_absolute_error(y_test, test_preds):.2f}")
  print(f"RMSE: {root_mean_squared_error(y_test, test_preds):.2f}")
  print(f"R2: {r2_score(y_test, test_preds):.4f}")

  model_dir.mkdir(parents=True, exist_ok=True)
  model_path = model_dir / "model.pkl"

  with model_path.open("wb") as file:
    pickle.dump(final_pipeline, file)

  print(f"\nПайплайн успешно сохранён в: {model_path.resolve()}")
  print(f"Размер файла: {model_path.stat().st_size / 1024:.1f} КБ")


if __name__ == "__main__":
  main()