#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-/models}"
MODEL_NAME="${MODEL_NAME:-smogy_detector}"
TRITON_HTTP_PORT="${TRITON_HTTP_PORT:-8000}"
TRITON_GRPC_PORT="${TRITON_GRPC_PORT:-8001}"
TRITON_METRICS_PORT="${TRITON_METRICS_PORT:-8002}"
APP_PORT="${PORT:-${APP_PORT:-5000}}"
TRITON_READY_TIMEOUT="${TRITON_READY_TIMEOUT:-300}"

echo "[entrypoint] model_dir=${MODEL_DIR} model_name=${MODEL_NAME}"
python3 /app/scripts/download_model.py

echo "[entrypoint] starting tritonserver"
tritonserver \
  --model-repository="${MODEL_DIR}" \
  --http-port="${TRITON_HTTP_PORT}" \
  --grpc-port="${TRITON_GRPC_PORT}" \
  --metrics-port="${TRITON_METRICS_PORT}" \
  --model-control-mode=none \
  --log-verbose=0 \
  --strict-readiness=true \
  --exit-on-error=false &
TRITON_PID=$!

echo "[entrypoint] waiting for triton readiness (timeout ${TRITON_READY_TIMEOUT}s)"
READY_URL="http://127.0.0.1:${TRITON_HTTP_PORT}/v2/health/ready"
for i in $(seq 1 "${TRITON_READY_TIMEOUT}"); do
  if curl -sf "${READY_URL}" > /dev/null; then
    echo "[entrypoint] triton is ready"
    break
  fi
  if ! kill -0 "${TRITON_PID}" 2>/dev/null; then
    echo "[entrypoint] triton exited unexpectedly" >&2
    exit 1
  fi
  if [ "${i}" -eq "${TRITON_READY_TIMEOUT}" ]; then
    echo "[entrypoint] triton readiness timeout" >&2
    exit 1
  fi
  sleep 1
done

echo "[entrypoint] starting gunicorn on :${APP_PORT}"
exec gunicorn --bind "0.0.0.0:${APP_PORT}" --workers "${GUNICORN_WORKERS:-1}" --threads "${GUNICORN_THREADS:-4}" --timeout "${GUNICORN_TIMEOUT:-300}" app:app