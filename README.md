# Real-time ML pipeline with MLOps (fraud detection)

End-to-end production-style system for **streaming fraud scoring**:

| Layer | Tech |
|-------|------|
| Streaming ingestion | **Redpanda** (Kafka API) + data-quality DLQ + circuit breaker |
| Feature store | Redis (`OnlineFeatureClient`, fast timeout) + Postgres (offline) |
| Experiment tracking | **MLflow** + multi-gate champion/challenger promotion (ROC-AUC, PR-AUC, Brier) + aliases |
| Training | Scaled LogReg, RF, GB, HistGB, Soft-Voting Ensemble, 4-way split, isotonic calibration, cost-sensitive threshold, slice metrics, feedback weighting |
| Serving | FastAPI, **shadow/challenger mode**, **hybrid policy rules**, signed baseline-centered explanations, reason codes, vectorized batch scoring, optional API key, atomic rollback |
| Drift + retrain | Mean + max single-feature **PSI**, **KS**, **Jensen-Shannon**, score drift, **live concept drift** (AUC / Brier) → Kafka `retrain` topic → trainer |
| Orchestration | Docker Compose (+ starter Kubernetes manifests) |
| CI/CD | GitHub Actions |
| Dashboards | Prometheus alerts (9 rules) + Grafana v3 |

## Architecture

```text
producer ──► transactions ──► stream-processor (circuit breaker + HTTP pool) ──► feature-store (Redis/Postgres)
                 │                     │
                 │ DQ reject           ▼
                 └──► transactions_dlq predictions topic
                                      │
serving (champion + shadow + rules) ◄─┴─ MLflow Model Registry ◄── trainer ◄── retrain topic ◄── drift-monitor
   │                                                                   ▲                     (PSI/KS/JS + concept drift)
   ├── /v1/feedback (live AUC/Brier + feedback.jsonl) ─────────────────┘
   └── /v1/rollback (atomic model_prev restore)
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

### Scoring & MLOps API

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness, active model version, shadow status |
| GET | `/ready` | Readiness; `503` until a model is loaded |
| GET | `/v1/model` | Model card, thresholds, and feature list |
| GET | `/v1/model/metrics` | Model comparison, slice metrics, calibration bins, feature importances |
| GET | `/v1/history` | Promotion, rejection, and rollback audit log |
| GET | `/v1/rules` | Active deterministic policy rules and threshold config |
| GET | `/v1/shadow/stats` | Shadow challenger agreement rate and score divergence |
| POST | `/v1/score` | Score one txn; returns ML + rule scores, decision, risk tier, reason codes, signed explanations, `X-Request-ID` |
| POST | `/v1/score/batch` | Vectorized batch scoring (up to 100 transactions) |
| POST | `/v1/feedback` | Store analyst label (optional features feed retraining + live AUC/Brier) |
| GET | `/v1/feedback/stats` | Feedback counts + rolling live evaluation metrics |
| POST | `/v1/reload` | Hot-reload champion and challenger artifacts |
| POST | `/v1/rollback` | Atomically restore previous champion (`model_prev.joblib`) |

Decisions: `allow` below the review band, `review` in the gray zone, `block` at or above the block threshold (or overridden by deterministic policy rules such as `BLOCKLIST_USER`, `EXTREME_VELOCITY_BURST`, or `HIGH_AMOUNT_HIGH_RISK_DEVICE`).

Set `API_KEY` to enforce `X-API-Key` authentication on mutating/scoring endpoints.

### Smoke test & benchmark

```bash
curl -s http://localhost:8080/health
curl -s http://localhost:8080/v1/model/metrics
curl -s -X POST http://localhost:8080/v1/score \
  -H "Content-Type: application/json" \
  -d "{\"user_id\":\"u-42\",\"amount\":920.5,\"merchant_category\":\"electronics\",\"country\":\"NG\",\"device_risk\":0.81,\"hour\":3}"
python scripts/benchmark.py --n 100
```

## Local development (without full stack)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
python -m services.trainer.train --offline       # trains 5 candidates + writes artifacts
python -m services.trainer.train --rollback      # restores model_prev.joblib
uvicorn services.serving.app:app --reload --port 8080
```

## CI/CD

`.github/workflows/ci.yml` runs unit tests, offline training, artifact checks, and service image builds on push/PR.

## Kubernetes

See `k8s/` for starter Deployments/Services (Redpanda operator / managed Kafka recommended in production). Serving uses `/health` for liveness and `/ready` for readiness.

## Disclaimer

Synthetic fraud labels for demos unless fed by production analyst labels. Detectors, rules, and drift thresholds are engineering controls, not a certified risk system.
