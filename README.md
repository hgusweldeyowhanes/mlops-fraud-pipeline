# Real-time ML pipeline with MLOps (fraud detection)

End-to-end system for **streaming fraud scoring**:

| Layer | Tech |
|-------|------|
| Streaming ingestion | **Redpanda** (Kafka API) |
| Feature store | Redis (online) + Postgres (offline) |
| Experiment tracking | **MLflow** |
| Serving | FastAPI + Prometheus metrics |
| Drift + retrain | Evidently-style PSI monitor → Kafka `retrain` topic → trainer |
| Orchestration | Docker Compose (+ optional Kubernetes manifests) |
| CI/CD | GitHub Actions |
| Dashboards | Prometheus + Grafana |

## Architecture

```text
producer ──► transactions ──► stream-processor ──► feature-store (Redis/Postgres)
                                      │
                                      ▼
                               predictions topic
                                      │
serving ◄── MLflow Model Registry ◄── trainer ◄── retrain topic ◄── drift-monitor
                                      │
                                   MLflow UI
```

## Quick start

```bash
cd mlops-fraud-pipeline
docker compose up --build
```

| Surface | URL |
|---------|-----|
| Serving API | http://localhost:8080/docs |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3000 (admin / admin) |
| Prometheus | http://localhost:9090 |
| Redpanda Console | http://localhost:8088 |

First boot trains a baseline model (trainer service), then the producer streams synthetic card transactions. Drift-monitor periodically compares live feature distributions to the training reference and publishes a retrain request when PSI exceeds the threshold.

### Smoke test

```bash
curl -s http://localhost:8080/health
curl -s -X POST http://localhost:8080/v1/score \
  -H "Content-Type: application/json" \
  -d "{\"user_id\":\"u-42\",\"amount\":920.5,\"merchant_category\":\"electronics\",\"country\":\"NG\",\"device_risk\":0.81,\"hour\":3}"
```

## Local development (without full stack)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
python -m services.trainer.train --offline   # writes model to ./artifacts
uvicorn services.serving.app:app --reload --port 8080
```

## CI/CD

`.github/workflows/ci.yml` runs lint/tests and builds service images on push/PR.

## Kubernetes

See `k8s/` for starter Deployments/Services (Redpanda operator / managed Kafka recommended in production).

## Disclaimer

Synthetic fraud labels for demos. Detectors and PSI thresholds are engineering controls, not a certified risk system.
