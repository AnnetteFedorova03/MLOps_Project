# MLOps_Project
Репозиторий для сдачи домашнего задания по ML/DL Ops Федорова Анна

## Прогнозирование стоимости аренды жилья

Индивидуальный проект по построению воспроизводимого ML-пайплайна с чтением данных из S3, обучением модели, трекингом экспериментов в MLflow, автотестами и развёртыванием REST API в Docker-контейнерах.

## Описание задачи и данных
* **Задача:** Регрессия — прогнозирование цены аренды жилья (`price`) по характеристикам объекта и дате снимка данных.
* **Источник данных:** S3-совместимое хранилище Yandex Object Storage.
* **Разделение выборок (Time-based split):** Данные разделены строго по времени снимка (`snapshot_date`) для исключения утечки из будущего:
  * **Train (`2026-03`):** 5 997 записей
  * **Validation (`2026-06`):** 7 193 записи
  * **Test (`2026-09`):** 6 961 запись
* **Признаки:** Координаты (`latitude`, `longitude`), вместимость и параметры жилья (`accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`), район и тип объекта (`neighbourhood_cleansed`, `property_type`, `room_type`), а также календарные признаки даты (`snapshot_month`, `snapshot_dayofweek`).
* **Модель и качество:** В процессе валидации сравниваются `Ridge`, `DecisionTreeRegressor` и `RandomForestRegressor`. Лучшая модель (`RandomForestRegressor`) объединяется с препроцессингом (`SimpleImputer`, `StandardScaler`, `OneHotEncoder` через `ColumnTransformer`) в единый `sklearn.pipeline.Pipeline` и сохраняется в `model.pkl`. Итоговые метрики на отложенной тестовой выборке (сентябрь 2026): **`MAE = 80.28`**, **`RMSE = 313.54`**, **`R² = 0.5663`**.

## Структура проекта
```text
MLOps_Project/
├── tests/                 # Модульные и API-тесты на pytest
│   ├── test_pipeline.py   # Тесты чтения из S3 (mock), пайплайна и сериализации
│   └── test_api.py        # Тесты эндпоинтов FastAPI через TestClient
├── 01_training.ipynb      # Исследование данных, чтение из S3 и базовая модель
├── 02_pipeline.ipynb      # Сравнение моделей и сборка sklearn Pipeline
├── 03_mlflow.ipynb        # Локальный трекинг экспериментов и сравнение запусков в MLflow
├── train.py               # Скрипт автоматического обучения и сохранения model.pkl
├── app.py                 # FastAPI-сервис для инференса модели
├── Dockerfile             # Образ для контейнера обучения (train)
├── Dockerfile.api         # Образ для контейнера API (api)
├── compose.yaml           # Оркестрация сервисов train и api с общим volume
├── requirements.txt       # Зависимости для обучения
├── requirements-api.txt   # Зависимости для API
├── .env.example           # Шаблон переменных окружения для подключения к S3
├── .dockerignore          # Исключения при сборке Docker-образов
├── .gitignore             # Исключения для Git (секреты, кэш, логи MLflow и тестов)
└── README.md              # Документация проекта
```

## Настройка переменных окружения (S3)
Ключи доступа не хранятся в репозитории и передаются через файл `.env`. Скопируйте шаблон `.env.example` в `.env` и заполните своими значениями:

```bash
cp .env.example .env
```

Необходимые переменные:
* `AWS_ACCESS_KEY_ID` — идентификатор статического ключа доступа S3.
* `AWS_SECRET_ACCESS_KEY` — секретный ключ доступа S3.
* `S3_ENDPOINT_URL` — адрес S3-хранилища.
* `S3_REGION_NAME` — регион бакета.
* `S3_BUCKET` — имя бакета с исходными данными.
* `S3_KEY` — путь к CSV-файлу внутри бакета.
* `MODEL_DIR` — директория внутри контейнера для сохранения и загрузки `model.pkl` (по умолчанию `/app/models`).

## Запуск проекта через Docker Compose
1. Убедитесь, что в корне проекта создан заполненный файл `.env`.
2. Запустите сборку и последовательное выполнение сервисов:
   ```bash
   docker compose up --build
   ```
3. Контейнер `train` скачает датасет из S3, обучит пайплайн, сохранит `model.pkl` в примонтированную директорию `./models` и завершится с кодом `0`.
4. После успешного завершения `train` автоматически запустится контейнер `api`, загрузит готовый `model.pkl` из volume и откроет сервер на порту `8000`.

## Проверка API и пример запроса
Интерактивная документация Swagger доступна после запуска по адресу: `http://localhost:8000/docs`.

### Пример `POST /predict` через `curl`
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
    "snapshot_dayofweek": 3
  }'
```

### Пример ответа
```json
{
  "predicted_price": 229.06
}
```

## Трекинг экспериментов в MLflow
В ноутбуке `03_mlflow.ipynb` реализовано локальное логирование экспериментов без поднятия отдельного сервера MLflow (`sqlite:///mlflow.db` и локальная директория `mlruns/`):
* переиспользуются функции загрузки данных из `train.py`;
* запускаются эксперименты с моделями `Ridge`, `DecisionTreeRegressor` и `RandomForestRegressor` с различными гиперпараметрами;
* в каждом запуске фиксируются гиперпараметры, метрики `MAE`, `RMSE`, `R²` на валидации и тесте, а также обученный `Pipeline` как артефакт;
* сравнение результатов выполняется в ноутбуке через `mlflow.search_runs()`.

## Запуск автотестов
Тесты в директории `tests/` работают локально на синтетических данных с использованием mock-объектов (без доступа к S3 и запущенного Docker):
```bash
pytest -v
```
Проверяются:
* чтение CSV с помощью mock-клиента S3 и подготовка признаков;
* преобразования `ColumnTransformer` и размерность предсказаний `Pipeline`;
* сохранение и загрузка `Pipeline` с проверкой идентичности прогнозов;
* работа эндпоинтов `GET /health` и `POST /predict` через `FastAPI TestClient`.