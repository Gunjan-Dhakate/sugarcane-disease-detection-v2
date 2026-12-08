# Sugarcane v2 — DenseNet201 Disease Detection API, Docker & AWS Deployment

**Target Roles:** Computer Vision Engineer, Production ML Engineer, MLOps / Python Backend  
**Upgrades:** Productionizes Gunjan's existing 5-class Sugarcane Leaf Disease Detection work (`DenseNet201`, 99.15% benchmark accuracy) with a FastAPI inference service, OpenCV/Pillow image preprocessing, PostgreSQL inference logging, Docker + Docker Compose containerization, and AWS EC2/S3/IAM deployment templates.

## Architecture
```
Client Image Upload (PNG/JPG)
        │
        ▼
FastAPI (/predict) ──▶ OpenCV / Pillow Resize (224x224) ──▶ DenseNet201 (.keras/.h5)
        │                                                            │
        ▼                                                            ▼
PostgreSQL Inference Log ◀──────────────────────────────── Class + Confidence + Advisory
```

## Quickstart
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
pytest
```

## Docker Compose (FastAPI + PostgreSQL)
```bash
docker compose up --build
```
See [`deploy/aws_deploy_guide.md`](./deploy/aws_deploy_guide.md) for AWS EC2 + S3 + IAM deployment.
