from app.api import app
from app.model_handler import load_feature_example


def test_health():
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "healthy"


def test_predict():
    client = app.test_client()
    response = client.post("/predict", json=load_feature_example())
    body = response.get_json()
    assert response.status_code == 200
    assert body["prediction"] in [0, 1]
    assert 0 <= body["probability"] <= 1
    assert body["model_version"] in ["v1", "v2"]


def test_schema():
    client = app.test_client()
    response = client.get("/schema")
    body = response.get_json()
    assert response.status_code == 200
    assert "LIMIT_BAL" in body["required_features"]
