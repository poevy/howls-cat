from __future__ import annotations

from pathlib import Path

import numpy as np

from model import load_weights, predict_proba, preprocess_image

EPSILON = 16.0 / 255.0
THRESHOLD = 0.9
BASE_IMAGE_PATH = Path("cat.png")
WEIGHTS_PATH = Path("weights.npz")
CLASS_NAMES = ["cat", "banana"]


def l_inf_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


def run_inference(candidate_image: str | Path) -> dict[str, float | str | bool]:
    if not BASE_IMAGE_PATH.exists() or not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            "Missing challenge assets. Run `python generate_assets.py` first."
        )

    base = preprocess_image(BASE_IMAGE_PATH)
    x = preprocess_image(candidate_image)
    linf = l_inf_distance(x, base)
    within_budget = linf <= EPSILON + 1e-6

    v, c = load_weights(WEIGHTS_PATH)
    probs = predict_proba(x, v, c)
    pred_idx = int(np.argmax(probs))
    pred_name = CLASS_NAMES[pred_idx]
    banana_conf = float(probs[1])

    granted = within_budget and pred_name == "banana" and banana_conf >= THRESHOLD
    return {
        "within_budget": within_budget,
        "linf_distance": linf,
        "predicted_class": pred_name,
        "banana_confidence": banana_conf,
        "granted": granted,
    }
