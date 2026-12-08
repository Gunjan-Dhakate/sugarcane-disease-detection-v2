"""FastAPI inference server for Sugarcane v2."""

from __future__ import annotations

import base64
import importlib.util
from pathlib import Path
import sys

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from db import InferenceLog, SessionLocal, init_db
from model_service import BENCHMARK_METRICS, SugarcaneInferenceService

app = FastAPI(title="Sugarcane v2 — Leaf Disease Detection API", version="2.0.0")
service = SugarcaneInferenceService()


class Base64ImageRequest(BaseModel):
    filename: str = Field(default="leaf.png")
    image_base64: str


def get_db():
    init_db()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _run_and_log(filename: str, content: bytes, db: Session) -> dict:
    if not content:
        raise HTTPException(status_code=400, detail="Image payload is empty.")
    try:
        result = service.predict(content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

    log = InferenceLog(
        filename=filename,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        model_mode=result["model_mode"],
        latency_ms=result["latency_ms"],
    )
    db.add(log)
    db.commit()
    return {"filename": log.filename, **result}


@app.get("/health")
def health():
    return {"status": "ok", "model_mode": service.mode}


@app.get("/model-benchmark")
def model_benchmark():
    return {"selected_model": "DenseNet201", "benchmarks": BENCHMARK_METRICS}


@app.post("/predict-base64")
def predict_disease_base64(payload: Base64ImageRequest, db: Session = Depends(get_db)):
    try:
        content = base64.b64decode(payload.image_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 encoding: {exc}") from exc
    return _run_and_log(payload.filename, content, db)


if importlib.util.find_spec("multipart") or importlib.util.find_spec("python_multipart"):

    @app.post("/predict")
    def predict_disease(file: UploadFile = File(...), db: Session = Depends(get_db)):
        content = file.file.read()
        return _run_and_log(file.filename or "upload.png", content, db)


@app.get("/predictions")
def list_predictions(limit: int = 20, db: Session = Depends(get_db)):
    rows = db.query(InferenceLog).order_by(InferenceLog.id.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "filename": r.filename,
            "predicted_class": r.predicted_class,
            "confidence": r.confidence,
            "model_mode": r.model_mode,
            "latency_ms": r.latency_ms,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]
