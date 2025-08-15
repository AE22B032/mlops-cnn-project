# MLOps CNN Project
# MLOps CNN Project

An end-to-end MLOps project for image classification:
- Data processing/versioning with DVC
- Training and experiment tracking with MLflow
- Model serving with FastAPI
- Monitoring with Prometheus and Grafana
- Deployment with Docker and Kubernetes (readiness & liveness probes)
- CI with GitHub Actions for tests and reproducible experiments

## Architecture
- Data flow: `data/raw -> (DVC) -> src/data_pipeline.py -> data/processed/train|val`
- Training: `src/train.py` reads `data/processed`, trains `SimpleCNN`, logs to MLflow, saves `models/latest_model.pt`
- Serving: `src/fastapi_app.py` exposes:
	- `POST /predict` — classify a single image upload
	- `GET /healthz` — app health
	- `GET /readyz` — readiness (model loaded)
	- `GET /metrics` — Prometheus metrics
- CI: `.github/workflows/mlops-ci.yaml` installs deps, runs tests, and executes `dvc repro`
- Deployment: `Dockerfile` builds a service image; `k8s/deployment.yaml` deploys with probes

## Project layout
- `src/data_pipeline.py` — Preprocess images: validate, resize (32x32), stratified split
- `src/train.py` — Train CNN, log metrics (train/val loss/acc), save `models/latest_model.pt`
- `src/model.py` — `SimpleCNN` architecture (2 conv blocks + FC)
- `src/fastapi_app.py` — FastAPI app with Prometheus metrics
- `src/predict.py` — CLI predictor using the saved model
- `dvc.yaml` — DVC stages: `preprocess` and `train`
- `tests/test_api.py` — API health and metrics tests
- `Dockerfile` — Container for serving with healthcheck
- `k8s/deployment.yaml` — K8s Deployment + Service with readiness/liveness probes
- `prometheus/prometheus.yml` — Scrape config for `/metrics`
- `grafana/dashboard.json` — Example dashboard (customize as needed)

## Environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data & DVC
1) Place your dataset as class folders:
```
data/
	raw/
		classA/
			a1.jpg
			a2.jpg
		classB/
			b1.jpg
			b2.jpg
```
2) Run preprocessing with DVC or directly:
```bash
dvc repro            # runs all stages in dvc.yaml
# or
python src/data_pipeline.py
```
Output is written to `data/processed/{train,val}/<class>/...`.

## Training & MLflow
```bash
python src/train.py --epochs 1 --lr 1e-3 --batch_size 32
```
Artifacts:
- Saved model: `models/latest_model.pt`
- MLflow runs: `./mlruns` (local filesystem)

Start MLflow UI locally:
```bash
mlflow ui --backend-store-uri ./mlruns --port 5000
```

## Serving (FastAPI)
Run locally:
```bash
uvicorn src.fastapi_app:app --host 0.0.0.0 --port 8000
```
Interactive docs: http://localhost:8000/docs

Sample curl:
```bash
curl -F "file=@path/to/image.jpg" http://localhost:8000/predict
```

Health/metrics:
- GET http://localhost:8000/healthz
- GET http://localhost:8000/readyz
- GET http://localhost:8000/metrics

## Monitoring (Prometheus & Grafana)
- Prometheus scrape target: `localhost:8000` with `metrics_path: /metrics` (see `prometheus/prometheus.yml`).
- Grafana: import `grafana/dashboard.json` and point to your Prometheus datasource.

## Docker
```bash
docker build -t cnn-fastapi:latest .
docker run --rm -p 8000:8000 cnn-fastapi:latest
```
The image exposes port 8000 and includes a HEALTHCHECK on `/healthz`.

## Kubernetes
Edit `k8s/deployment.yaml` to set your image:
```yaml
image: your-dockerhub-username/cnn-fastapi:latest
```
Apply:
```bash
kubectl apply -f k8s/deployment.yaml
```
Probes:
- readinessProbe: `/readyz`
- livenessProbe: `/livez`

## CI/CD
GitHub Actions workflow `.github/workflows/mlops-ci.yaml`:
- Sets up Python, installs dependencies
- Verifies core imports
- Runs tests with `pytest`
- Runs `dvc repro` if `dvc.yaml` is present

Extend CI to build/push Docker image and deploy to K8s as needed.

## Model details
- Input: RGB 32x32
- Architecture: 2 conv layers (32, 64) + maxpool, then FC (256 -> num_classes)
- Loss: CrossEntropy
- Optimizer: Adam

## Reproducibility tips
- Use DVC to version data and pipeline stages
- Keep hyperparameters in CLI flags or a params file and log them to MLflow
- Pin dependencies in `requirements.txt`

## Troubleshooting
- “Model not loaded” on `/predict`: ensure `models/latest_model.pt` exists (train first)
- Type errors around sklearn: install scikit-learn or rely on built-in fallback splitter
- Docker healthcheck failing: confirm the app is running and accessible on port 8000

## License
MIT — see `LICENSE`.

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
