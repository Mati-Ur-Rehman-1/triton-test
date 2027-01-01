import os


class Config:
    # Model / Hugging Face
    HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "onnx-community/SMOGY-Ai-images-detector-ONNX")
    HF_MODEL_FILE = os.getenv("HF_MODEL_FILE", "onnx/model.onnx")  # or onnx/model_quantized.onnx
    HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    MODEL_DIR = os.getenv("MODEL_DIR", "/models")
    MODEL_NAME = os.getenv("MODEL_NAME", "smogy_detector")
    MODEL_VERSION = os.getenv("MODEL_VERSION", "1")

    # Triton
    TRITON_URL = os.getenv("TRITON_URL", "http://127.0.0.1:8000")
    TRITON_HTTP_PORT = int(os.getenv("TRITON_HTTP_PORT", "8000"))
    TRITON_GRPC_PORT = int(os.getenv("TRITON_GRPC_PORT", "8001"))
    TRITON_METRICS_PORT = int(os.getenv("TRITON_METRICS_PORT", "8002"))
    TRITON_READY_TIMEOUT = int(os.getenv("TRITON_READY_TIMEOUT", "300"))

    # Batching / limits
    MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "16"))
    TRITON_PREFERRED_BATCH = os.getenv("TRITON_PREFERRED_BATCH", "4,8")
    TRITON_MAX_QUEUE_DELAY_US = int(os.getenv("TRITON_MAX_QUEUE_DELAY_US", "200"))
    MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))

    # Server
    APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
    APP_PORT = int(os.getenv("PORT", os.getenv("APP_PORT", "5000")))

    # Labels (match model config)
    ID2LABEL = {0: "artificial", 1: "human"}

    @classmethod
    def model_repo_path(cls):
        return os.path.join(cls.MODEL_DIR, cls.MODEL_NAME)

    @classmethod
    def model_version_path(cls):
        return os.path.join(cls.model_repo_path(), cls.MODEL_VERSION)

    @classmethod
    def model_onnx_path(cls):
        return os.path.join(cls.model_version_path(), "model.onnx")