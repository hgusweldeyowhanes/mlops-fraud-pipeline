# Kubernetes starter manifests

Apply after building/pushing `mlops-fraud-pipeline:latest` and provisioning Redpanda, Redis, Postgres, and MLflow (operators or managed services recommended).

```bash
kubectl apply -f namespace.yaml
kubectl apply -f configmap.yaml
kubectl apply -f trainer.yaml
kubectl apply -f serving.yaml
kubectl apply -f stream.yaml
```

Serving readiness uses `/ready` and liveness uses `/health`.

For local demos prefer `docker compose up --build` in the project root.
