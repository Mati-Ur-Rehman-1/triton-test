# Triton base image includes tritonserver + python3. No PyTorch needed.
# Model is downloaded at container START on the VM (not during docker build).
FROM nvcr.io/nvidia/tritonserver:26.09-py3

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    MODEL_DIR=/models \
    MODEL_NAME=smogy_detector \
    MODEL_VERSION=1 \
    HF_MODEL_REPO=onnx-community/SMOGY-Ai-images-detector-ONNX \
    HF_MODEL_FILE=onnx/model.onnx \
    MAX_BATCH_SIZE=8 \
    TRITON_PREFERRED_BATCH= \
    TRITON_MAX_QUEUE_DELAY_US=50000 \
    MAX_UPLOAD_MB=30 \
    TRITON_HTTP_PORT=8000 \
    TRITON_GRPC_PORT=8001 \
    TRITON_METRICS_PORT=8002 \
    PORT=5000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /app/requirements.txt

COPY . /app
RUN chmod +x /app/scripts/entrypoint.sh

EXPOSE 5000
# Triton internal ports (not exposed by CapRover): 8000/8001/8002

ENTRYPOINT ["/app/scripts/entrypoint.sh"]