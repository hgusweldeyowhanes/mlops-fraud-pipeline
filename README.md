# Real-time ML pipeline with MLOps (fraud detection)

End-to-end system for **streaming fraud scoring**:

| Layer | Tech |
|-------|------|
| Streaming ingestion | **Redpanda** (Kafka API) + data-quality DLQ |
| Feature store | Redis (online) + Postgres (offline) |
| Experiment tracking | **MLflow** + champion/challenger promotion |
| Serving | FastAPI, calibrated scores, explanations, batch + feedback |
| Drift + retrain | PSI + KS + score drift → Kafka `retrain` topic → trainer |
| Orchestration | Docker Compose (+ optional Kubernetes manifests) |
| CI/CD | GitHub Actions |
| Dashboards | Prometheus alerts + Grafana |

## Architecture

```text
producer ──► transactions ──► stream-processor ──► feature-store (Redis/Postgres)
                 │                     │
                 │ DQ reject           ▼
                 └──► transactions_dlq predictions topic
                                      │
serving ◄── MLflow Model Registry ◄── trainer ◄── retrain topic ◄── drift-monitor
   │                                  │
   └── feedback labels             MLflow UI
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

First boot trains a baseline model (trainer service), then the producer streams synthetic card transactions. After a few hundred events the producer ramps fraud-like traffic so the drift monitor can fire. Drift-monitor compares live feature and score distributions to the training reference (PSI and KS) and publishes a retrain request when a threshold is crossed. The trainer calibrates candidates, tunes the decision threshold, and promotes a challenger only when ROC AUC stays within tolerance of the current champion.

### Scoring API

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness and loaded model version |
| GET | `/ready` | Readiness; `503` until a model is loaded |
| GET | `/v1/model` | Model card, threshold, and feature list |
| POST | `/v1/score` | Score one transaction; returns decision + explanations |
| POST | `/v1/score/batch` | Score up to 100 transactions |
| POST | `/v1/feedback` | Store an analyst fraud/legit label |
| GET | `/v1/feedback/stats` | Feedback counts |
| POST | `/v1/reload` | Force a model reload from artifacts |

Decisions: `allow` below the review band, `review` in the gray zone, `block` at or above the block threshold. `is_fraud` still uses the trained model threshold.

### Smoke test

```bash
curl -s http://localhost:8080/health
curl -s http://localhost:8080/ready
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

`.github/workflows/ci.yml` runs unit tests, offline training, artifact checks, and service image builds on push/PR.

## Kubernetes

See `k8s/` for starter Deployments/Services (Redpanda operator / managed Kafka recommended in production). Serving uses `/health` for liveness and `/ready` for readiness.

## Disclaimer

Synthetic fraud labels for demos. Detectors and PSI thresholds are engineering controls, not a certified risk system.
