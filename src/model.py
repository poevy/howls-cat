from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = 32
NUM_PIXELS = IMAGE_SIZE * IMAGE_SIZE


def load_weights(weights_path: str | Path = "weights.npz") -> tuple[np.ndarray, float]:
    data = np.load(weights_path)
    v = data["v"].astype(np.float32)
    c = float(data["c"])
    if v.shape != (NUM_PIXELS,):
        raise ValueError(f"Expected v shape {(NUM_PIXELS,)}, got {v.shape}")
    return v, c


def preprocess_image(image_path: str | Path) -> np.ndarray:
    img = Image.open(image_path).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr.reshape(-1)


def logits(x: np.ndarray, v: np.ndarray, c: float) -> np.ndarray:
    # class 0 = cat, class 1 = banana
    return np.array([0.0, float(np.dot(x, v) + c)], dtype=np.float32)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    ez = np.exp(z)
    return ez / np.sum(ez)


def predict_proba(x: np.ndarray, v: np.ndarray, c: float) -> np.ndarray:
    return softmax(logits(x, v, c))
