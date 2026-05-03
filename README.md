# Credit Card Default ML Deployment

Готовый учебный проект по дисциплине «Внедрение моделей машинного обучения».

## Цель проекта
Разработка и внедрение production-like сервиса машинного обучения для прогнозирования дефолта по кредитным картам на датасете `Default of Credit Card Clients`.

## Стек
Python, scikit-learn, Flask, Gunicorn, Docker, Docker Compose, pytest.

## Структура проекта
```text
credit-card-ml-deployment/
├── app/
│   ├── __init__.py
│   ├── api.py
│   └── model_handler.py
├── data/
│   └── UCI_Credit_Card.csv
├── models/
│   ├── train_model.py
│   ├── model_v1.joblib
│   ├── model_v2.joblib
│   ├── metrics.json
│   └── example_request.json
├── tests/
│   └── test_api.py
├── logs/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── ARCHITECTURE.md
├── ab_test_plan.md
└── README.md
```

## Установка и локальный запуск
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python models/train_model.py
python -m app.api
```

Сервис будет доступен на `http://localhost:5000`.

## Проверка API
Healthcheck:
```bash
curl http://localhost:5000/health
```

Схема признаков:
```bash
curl http://localhost:5000/schema
```

Пример прогноза:
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d @models/example_request.json
```

Пример ответа:
```json
{
  "prediction": 0,
  "probability": 0.217,
  "model_version": "v1"
}
```

`prediction = 1` означает прогноз дефолта в следующем месяце. `probability` — вероятность дефолта.

## Docker
Сборка образа:
```bash
docker build -t credit-card-ml-api:latest .
```

Запуск контейнера:
```bash
docker run --rm -p 5000:5000 credit-card-ml-api:latest
```

Публикация в Docker Hub:
```bash
docker tag credit-card-ml-api:latest YOUR_DOCKERHUB_LOGIN/credit-card-ml-api:latest
docker push YOUR_DOCKERHUB_LOGIN/credit-card-ml-api:latest
```

После публикации замените строку ниже на свою ссылку:

Docker Hub image: `https://hub.docker.com/r/YOUR_DOCKERHUB_LOGIN/credit-card-ml-api`

## Docker Compose
Обычный режим:
```bash
docker compose up --build credit-card-ml-api
```

A/B-режим на порту 5001:
```bash
docker compose up --build credit-card-ml-api-ab
```

## A/B-тестирование
В проекте есть две версии модели:
- `v1` — LogisticRegression;
- `v2` — RandomForestClassifier.

Для включения случайного распределения трафика 50/50:
```bash
AB_TEST_MODE=true python -m app.api
```

Подробный план описан в `ab_test_plan.md`.

## Архитектура и MLOps-концепты
Архитектурное обоснование, RabbitMQ, JSON-логирование, DVC, MLflow, ONNX-ML и роль Gunicorn/NGINX описаны в `ARCHITECTURE.md`.

## Тесты
```bash
pytest
```

## Метрики моделей
Метрики после обучения сохраняются в `models/metrics.json`. Основной фокус — F1-score для класса дефолта.
