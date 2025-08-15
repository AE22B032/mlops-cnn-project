from io import BytesIO
from typing import Optional

import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from torchvision import transforms

app = FastAPI(title="CNN Image Classifier")

PREDICTIONS = Counter("predictions_total", "Total predictions served")
PREDICTION_LATENCY = Histogram("prediction_latency_seconds", "Time spent processing predictions")
MODEL_LOADED = Gauge("model_loaded", "1 if model is loaded, else 0")
READINESS = Gauge("readiness", "1 if app is ready, else 0")

model: Optional[torch.nn.Module] = None

def load_model(path: str = "models/latest_model.pt") -> Optional[torch.nn.Module]:
    global model
    try:
        model = torch.load(path, map_location="cpu")
        model.eval()
        MODEL_LOADED.set(1)
        READINESS.set(1)
        return model
    except Exception:
        MODEL_LOADED.set(0)
        READINESS.set(0)
        return None


transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])


@app.on_event("startup")
def _startup():
    load_model()


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    return {"ready": MODEL_LOADED._value.get() == 1.0}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
@PREDICTION_LATENCY.time()
async def predict_image(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    contents = await file.read()
    image = Image.open(BytesIO(contents)).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor)
        pred = outputs.argmax(dim=1).item()
    PREDICTIONS.inc()
    return {"class": int(pred)}
