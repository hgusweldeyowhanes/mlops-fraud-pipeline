#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${SERVING_URL:-http://localhost:8080}"
HEADER=()
if [[ -n "${API_KEY:-}" ]]; then
  HEADER=(-H "X-API-Key: ${API_KEY}")
fi

echo "==> /health"
curl -sf "${BASE_URL}/health" | tee /tmp/mlops-health.json
echo
echo "==> /ready"
curl -sf "${BASE_URL}/ready" | tee /tmp/mlops-ready.json
echo
echo "==> /v1/model/metrics"
curl -sf "${BASE_URL}/v1/model/metrics" | tee /tmp/mlops-metrics.json
echo
echo "==> /v1/shadow/stats"
curl -sf "${BASE_URL}/v1/shadow/stats" | tee /tmp/mlops-shadow.json
echo
echo "==> /v1/history"
curl -sf "${BASE_URL}/v1/history" | tee /tmp/mlops-history.json
echo
echo "==> /v1/score"
curl -sf -D - -X POST "${BASE_URL}/v1/score" \
  -H "Content-Type: application/json" \
  "${HEADER[@]}" \
  -d '{"user_id":"u-42","amount":1620.5,"merchant_category":"electronics","country":"NG","device_risk":0.89,"hour":3}'
echo
echo "==> /v1/feedback/stats"
curl -sf "${BASE_URL}/v1/feedback/stats"
echo
