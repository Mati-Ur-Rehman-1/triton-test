import time
import numpy as np
from flask import Flask, jsonify, request
from flasgger import Swagger

from config import Config
from preprocessing import preprocess_image, preprocess_batch, softmax, PreprocessError
from triton_client import TritonClient, TritonError

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = Config.MAX_UPLOAD_MB * 1024 * 1024
app.config["SWAGGER"] = {"openapi": "3.0.3"}

swagger_config = {
    "headers": [],
    "specs": [
        {
            "endpoint": "apispec",
            "route": "/swagger.json",
            "rule_filter": lambda rule: True,
            "model_filter": lambda tag: True,
        }
    ],
    "static_url_path": "/flasgger_static",
    "swagger_ui": True,
    "specs_route": "/apidocs/",
}
swagger_template = {
    "info": {
        "title": "SMOGY AI Image Detector API",
        "description": (
            "Detects whether an image is AI-generated or human-made using "
            "Smogy/SMOGY-Ai-images-detector served via Triton Inference Server (ONNX). "
            "License: cc-by-nc-4.0 (non-commercial demo use)."
        ),
        "version": "1.0.0",
    },
    "tags": [
        {"name": "Health", "description": "Service health"},
        {"name": "Prediction", "description": "Image classification"},
    ],
}
swagger = Swagger(app, config=swagger_config, template=swagger_template)

client = TritonClient()


def _result_from_scores(scores: np.ndarray):
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    probs = softmax(scores)
    idx = int(np.argmax(probs))
    label = Config.ID2LABEL.get(idx, str(idx))
    return {
        "label": label,
        "confidence": float(probs[idx]),
        "scores": {Config.ID2LABEL.get(i, str(i)): float(p) for i, p in enumerate(probs)},
    }


@app.get("/health")
def health():
    """Liveness check.
    ---
    tags: [Health]
    responses:
      200:
        description: Service is up
        content:
          application/json:
            schema:
              type: object
              properties:
                status: {type: string, example: ok}
    """
    return jsonify({"status": "ok"})


@app.get("/ready")
def ready():
    """Readiness check (Triton model loaded).
    ---
    tags: [Health]
    responses:
      200:
        description: Model is ready
      503:
        description: Model not ready
    """
    if client.is_model_ready():
        return jsonify({"status": "ready", "model": Config.MODEL_NAME})
    return jsonify({"status": "not_ready", "model": Config.MODEL_NAME}), 503


@app.post("/predict")
def predict():
    """Classify a single image as AI-generated or human.
    ---
    tags: [Prediction]
    requestBody:
      required: true
      content:
        multipart/form-data:
          schema:
            type: object
            required: [file]
            properties:
              file:
                type: string
                format: binary
                description: Image file (jpg/png/webp/bmp)
    responses:
      200:
        description: Prediction result
        content:
          application/json:
            schema:
              type: object
              properties:
                label: {type: string, enum: [artificial, human]}
                confidence: {type: number}
                scores:
                  type: object
                  properties:
                    artificial: {type: number}
                    human: {type: number}
                model: {type: string}
                inference_ms: {type: number}
      400:
        description: Bad request
      503:
        description: Model not ready
    """
    if "file" not in request.files:
        return jsonify({"error": "missing form field 'file'"}), 400
    f = request.files["file"]
    if not f or f.filename == "":
        return jsonify({"error": "empty filename"}), 400
    try:
        batch = preprocess_batch([f.stream])
    except PreprocessError as exc:
        return jsonify({"error": str(exc)}), 400
    try:
        out, latency_ms = client.infer(batch)
    except TritonError as exc:
        status = 503 if exc.status_code in (502, 503) else exc.status_code
        return jsonify({"error": str(exc), "detail": exc.payload}), status
    result = _result_from_scores(out[0])
    result["model"] = Config.MODEL_NAME
    result["inference_ms"] = round(latency_ms, 2)
    return jsonify(result)


@app.post("/predict/batch")
def predict_batch():
    """Classify multiple images in one request (batched inference).
    ---
    tags: [Prediction]
    requestBody:
      required: true
      content:
        multipart/form-data:
          schema:
            type: object
            required: [files]
            properties:
              files:
                type: array
                items:
                  type: string
                  format: binary
                description: Multiple image files (same form field name 'files')
    responses:
      200:
        description: Batch prediction results
        content:
          application/json:
            schema:
              type: object
              properties:
                count: {type: integer}
                total_ms: {type: number}
                results:
                  type: array
                  items:
                    type: object
                    properties:
                      index: {type: integer}
                      filename: {type: string}
                      label: {type: string}
                      confidence: {type: number}
                      scores: {type: object}
      400:
        description: Bad request
      413:
        description: Batch too large
      503:
        description: Model not ready
    """
    files = request.files.getlist("files")
    if not files:
        # allow single-file field name for convenience
        files = request.files.getlist("file")
    files = [f for f in files if f and f.filename]
    if not files:
        return jsonify({"error": "missing form field 'files' (upload one or more images)"}), 400
    if len(files) > Config.MAX_BATCH_SIZE:
        return jsonify({"error": f"too many files: {len(files)} > MAX_BATCH_SIZE={Config.MAX_BATCH_SIZE}"}), 413

    t0 = time.perf_counter()
    try:
        batch = preprocess_batch([f.stream for f in files])
    except PreprocessError as exc:
        return jsonify({"error": str(exc)}), 400
    try:
        out, infer_ms = client.infer(batch)
    except TritonError as exc:
        status = 503 if exc.status_code in (502, 503) else exc.status_code
        return jsonify({"error": str(exc), "detail": exc.payload}), status

    results = []
    for i, f in enumerate(files):
        r = _result_from_scores(out[i])
        r["index"] = i
        r["filename"] = f.filename
        results.append(r)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return jsonify({"count": len(results), "total_ms": round(total_ms, 2), "inference_ms": round(infer_ms, 2), "results": results})


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": f"payload too large (max {Config.MAX_UPLOAD_MB} MB)"}), 413


@app.errorhandler(Exception)
def handle_unexpected(exc):
    return jsonify({"error": "internal_error", "detail": str(exc)}), 500


if __name__ == "__main__":
    app.run(host=Config.APP_HOST, port=Config.APP_PORT)