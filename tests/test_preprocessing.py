import io
import numpy as np
import pytest
from PIL import Image

from preprocessing import preprocess_image, preprocess_batch, softmax, PreprocessError


def make_image_bytes(size=(320, 240), color=(128, 64, 32), fmt="PNG"):
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_preprocess_image_shape_and_range():
    arr = preprocess_image(make_image_bytes())
    assert arr.shape == (3, 224, 224)
    assert arr.dtype == np.float32
    assert np.isfinite(arr).all()
    # normalized values should be roughly in a sane range
    assert arr.min() > -5 and arr.max() < 5


def test_preprocess_batch_stacks():
    b = preprocess_batch([make_image_bytes(color=(255, 0, 0)), make_image_bytes(color=(0, 255, 0))])
    assert b.shape == (2, 3, 224, 224)
    assert b.dtype == np.float32


def test_preprocess_invalid():
    with pytest.raises(PreprocessError):
        preprocess_image(b"not an image")


def test_softmax():
    p = softmax(np.array([2.0, 1.0], dtype=np.float32))
    assert np.isclose(p.sum(), 1.0)
    assert p[0] > p[1]