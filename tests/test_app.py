from src.app import app
from src.model import FEATURE_COUNT


def test_health_and_metrics_routes():
    client = app.test_client()
    assert client.get("/health").status_code == 200
    assert "roc_auc" in client.get("/metrics").json


def test_predict_validates_input_and_returns_probability():
    client = app.test_client()
    response = client.post("/predict", json={"features": [0.0] * FEATURE_COUNT})
    assert response.status_code == 200
    assert 0.0 <= response.json["churn_probability"] <= 1.0


def test_predict_rejects_bad_feature_count():
    response = app.test_client().post("/predict", json={"features": [0.0]})
    assert response.status_code == 400
