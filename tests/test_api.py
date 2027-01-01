import io
import json
import numpy as np
from PIL import Image

import app as app_module


def make_image_bytes():
    img = Image.new("RGB", (64, 64), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeClient:
    def __init__(self, scores):
        self.scores = np.array(scores, dtype=np.float32)
        self.ready = True
        self.last_batch = None

    def is_model_ready(self):
        return self.ready

    def infer(self, batch):
        self.last_batch = batch
        n = batch.shape[0]
        return np.repeat(self.scores[None, :], n, axis=0), 12.3


def test_swagger_spec():
    client = app_module.app.test_client()
    j = client.get("/swagger.json").get_json()
    assert j.get("openapi") == "3.0.3"
    assert "swagger" not in j
    assert "/predict" in j["paths"]
    assert "/predict/batch" in j["paths"]


def test_health():
    client = app_module.app.test_client()
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"


def test_ready_not_ready():
    app_module.client = FakeClient([0.1, 0.9])
    app_module.client.ready = False
    client = app_module.app.test_client()
    r = client.get("/ready")
    assert r.status_code == 503


def test_predict_single():
    app_module.client = FakeClient([-1.0, 2.0])  # favors human (index 1)
    client = app_module.app.test_client()
    data = {"file": (io.BytesIO(make_image_bytes()), "test.png")}
    r = client.post("/predict", data=data, content_type="multipart/form-data")
    assert r.status_code == 200
    body = r.get_json()
    assert body["label"] == "human"
    assert 0 <= body["confidence"] <= 1
    assert "artificial" in body["scores"] and "human" in body["scores"]
    assert app_module.client.last_batch.shape == (1, 3, 224, 224)


def test_predict_batch():
    app_module.client = FakeClient([3.0, -1.0])  # favors artificial (index 0)
    client = app_module.app.test_client()
    data = {
        "files": [
            (io.BytesIO(make_image_bytes()), "a.png"),
            (io.BytesIO(make_image_bytes()), "b.jpg"),
        ]
    }
    r = client.post("/predict/batch", data=data, content_type="multipart/form-data")
    assert r.status_code == 200
    body = r.get_json()
    assert body["count"] == 2
    assert len(body["results"]) == 2
    assert all(x["label"] == "artificial" for x in body["results"])
    assert app_module.client.last_batch.shape == (2, 3, 224, 224)


def test_predict_missing_file():
    app_module.client = FakeClient([0.0, 0.0])
    client = app_module.app.test_client()
    r = client.post("/predict", data={}, content_type="multipart/form-data")
    assert r.status_code == 400