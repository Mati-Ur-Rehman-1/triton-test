import time
import numpy as np
import requests

from config import Config


class TritonError(RuntimeError):
    def __init__(self, message, status_code=502, payload=None):
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


class TritonClient:
    def __init__(self, base_url=None, model_name=None):
        self.base_url = (base_url or Config.TRITON_URL).rstrip("/")
        self.model_name = model_name or Config.MODEL_NAME
        self.session = requests.Session()
        self._input_name = None
        self._output_name = None

    @property
    def model_url(self):
        return f"{self.base_url}/v2/models/{self.model_name}"

    def is_server_ready(self) -> bool:
        try:
            r = self.session.get(f"{self.base_url}/v2/health/ready", timeout=3)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def is_model_ready(self) -> bool:
        try:
            r = self.session.get(f"{self.model_url}/ready", timeout=3)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def _fetch_metadata(self):
        if self._input_name and self._output_name:
            return
        r = self.session.get(f"{self.model_url}", timeout=10)
        if r.status_code != 200:
            raise TritonError("failed to fetch model metadata", status_code=502, payload=_safe_json(r))
        meta = r.json()
        inputs = meta.get("inputs") or []
        outputs = meta.get("outputs") or []
        if not inputs or not outputs:
            raise TritonError("model metadata missing inputs/outputs", status_code=502, payload=meta)
        self._input_name = inputs[0]["name"]
        self._output_name = outputs[0]["name"]

    def infer(self, batch: np.ndarray):
        self._fetch_metadata()
        if batch.ndim != 4:
            raise ValueError("batch must have shape [N,C,H,W]")
        payload = {
            "inputs": [
                {
                    "name": self._input_name,
                    "shape": list(batch.shape),
                    "datatype": "FP32",
                    "data": batch.reshape(-1).tolist(),
                }
            ],
            "outputs": [{"name": self._output_name}],
        }
        t0 = time.perf_counter()
        try:
            r = self.session.post(f"{self.model_url}/infer", json=payload, timeout=120)
        except requests.RequestException as exc:
            raise TritonError(f"triton request failed: {exc}", status_code=502) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if r.status_code != 200:
            raise TritonError("triton inference failed", status_code=502, payload=_safe_json(r))
        body = r.json()
        out = None
        for item in body.get("outputs", []):
            if item.get("name") == self._output_name:
                out = item
                break
        if out is None and body.get("outputs"):
            out = body["outputs"][0]
        if out is None:
            raise TritonError("triton response missing outputs", status_code=502, payload=body)
        data = np.array(out.get("data", []), dtype=np.float32)
        shape = out.get("shape") or [batch.shape[0], -1]
        try:
            data = data.reshape(shape)
        except ValueError:
            data = data.reshape(batch.shape[0], -1)
        return data, latency_ms


def _safe_json(response):
    try:
        return response.json()
    except Exception:
        return {"text": response.text[:500]}