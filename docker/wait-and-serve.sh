#!/bin/bash
set -euo pipefail

MODEL_NAME="$1"
PORT="$2"
ALIAS="${MODEL_ALIAS:-production}"
TRACKING_URI="${MLFLOW_TRACKING_URI:-http://mlflow:5000}"

wait_for_model() {
  curl -sf "${TRACKING_URI}/api/2.0/mlflow/registered-models/get?name=${MODEL_NAME}" > /dev/null
}

wait_for_alias() {
  curl -sf "${TRACKING_URI}/api/2.0/mlflow/registered-models/get?name=${MODEL_NAME}" \
    | grep -q "\"${ALIAS}\""
}

echo "Waiting for registered model: ${MODEL_NAME}"
until wait_for_model; do
  echo "Model ${MODEL_NAME} not found yet, retry in 5s..."
  sleep 5
done

if [[ "${ALIAS}" == "latest" ]]; then
  MODEL_URI="models:/${MODEL_NAME}/latest"
else
  echo "Waiting for alias '${ALIAS}' on model ${MODEL_NAME}"
  until wait_for_alias; do
    echo "Alias '${ALIAS}' not set yet."
    echo "  UI: Models -> ${MODEL_NAME} -> version -> Add alias '${ALIAS}'"
    sleep 5
  done
  MODEL_URI="models:/${MODEL_NAME}@${ALIAS}"
fi

echo "Starting serve: ${MODEL_URI} on port ${PORT}"
exec mlflow models serve \
  -m "${MODEL_URI}" \
  -p "${PORT}" \
  --host 0.0.0.0 \
  --env-manager local
