import io
import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ALLOWED_MODES = {"RGB", "RGBA", "L", "CMYK"}


class PreprocessError(ValueError):
    pass


def _load_image(source) -> Image.Image:
    try:
        if isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(source))
        elif hasattr(source, "read"):
            data = source.read()
            if not data:
                raise PreprocessError("empty file")
            img = Image.open(io.BytesIO(data))
        else:
            img = Image.open(source)
        img.load()
    except PreprocessError:
        raise
    except (UnidentifiedImageError, OSError) as exc:
        raise PreprocessError(f"invalid image: {exc}") from exc
    if img.mode not in ALLOWED_MODES and img.mode != "P":
        raise PreprocessError(f"unsupported image mode: {img.mode}")
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def preprocess_image(source) -> np.ndarray:
    """Return float32 CHW array shaped (3, 224, 224)."""
    img = _load_image(source)
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return arr.astype(np.float32, copy=False)


def preprocess_batch(sources) -> np.ndarray:
    if not sources:
        raise PreprocessError("no images provided")
    items = [preprocess_image(s) for s in sources]
    return np.stack(items, axis=0).astype(np.float32, copy=False)


def softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)