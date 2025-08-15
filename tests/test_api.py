from fastapi.testclient import TestClient
from src.fastapi_app import app


def test_healthz():
	client = TestClient(app)
	r = client.get("/healthz")
	assert r.status_code == 200
	assert r.json()["status"] == "ok"


def test_metrics_exposed():
	client = TestClient(app)
	r = client.get("/metrics")
	assert r.status_code == 200
