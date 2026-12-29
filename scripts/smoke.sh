#!/usr/bin/env bash
set -euo pipefail
curl -sf http://localhost:8080/health | tee /tmp/mlops-health.json
echo
curl -sf http://localhost:8080/ready | tee /tmp/mlops-ready.json
echo
curl -sf http://localhost:8080/v1/model | tee /tmp/mlops-model.json
echo
curl -sf -X POST http://localhost:8080/v1/score \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u-42","amount":920.5,"merchant_category":"electronics","country":"NG","device_risk":0.81,"hour":3}'
echo
