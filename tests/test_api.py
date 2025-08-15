from fastapi.testclient import TestClient
from src.fastapi_app import app


client = TestClient(app)


def test_healthz():
	r = client.get("/healthz")
	assert r.status_code == 200
	assert r.json()["status"] == "ok"


def test_metrics_exposed():
	r = client.get("/metrics")
	assert r.status_code == 200
	assert "predictions_total" in r.text
