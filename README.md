# MLOps CNN Project

This project demonstrates an end-to-end MLOps workflow:

- Data versioning and preprocessing with DVC
- CNN training with PyTorch and tracking with MLflow
- Serving with FastAPI (health, readiness, metrics)
- Monitoring with Prometheus and Grafana
- Containerization with Docker and deployment with Kubernetes (probes)

## Quickstart

1) Create environment and install deps

```
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

2) Prepare data and train

```
python src/data_pipeline.py
python src/train.py --epochs 1
```

3) Serve API

```
uvicorn src.fastapi_app:app --reload --port 8000
```

4) Prometheus scrape metrics at http://localhost:8000/metrics

## Docker

```
docker build -t mlops-cnn:latest .
docker run -p 8000:8000 mlops-cnn:latest
```

## Kubernetes

```
kubectl apply -f k8s/deployment.yaml
```

## Tests

```
pytest -q
```
