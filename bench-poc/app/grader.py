"""DR grading with a pluggable ONNX model.

The model is not shipped in this repo. Put two files in models/:
  dr_model.onnx  - the network
  dr_model.json  - its card (name, licence, input size, normalisation, output type)
tools/export_model.py writes both.

If no model is installed the app still runs the quality gate and says
"No DR model installed". It never makes up a grade.

RESEARCH PROTOTYPE - NOT FOR DIAGNOSIS.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np

from .config import ICDR_GRADES, MODELS_DIR, REFERABLE_FROM_GRADE
from .quality import fov_bbox

_lock = threading.Lock()
_cache: dict = {}


def _paths(models_dir: Path) -> tuple[Path, Path]:
    return models_dir / "dr_model.onnx", models_dir / "dr_model.json"


def model_info(models_dir: Path = MODELS_DIR) -> dict | None:
    onnx_path, card_path = _paths(models_dir)
    if not (onnx_path.exists() and card_path.exists()):
        return None
    card = json.loads(card_path.read_text())
    card["file"] = onnx_path.name
    return card


def _session(models_dir: Path):
    import onnxruntime as ort

    onnx_path, _ = _paths(models_dir)
    key = (str(onnx_path), onnx_path.stat().st_mtime)
    with _lock:
        if _cache.get("key") != key:
            _cache["sess"] = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            _cache["key"] = key
        return _cache["sess"]


def preprocess(img_bgr: np.ndarray, card: dict) -> np.ndarray:
    """Crop to the retina, pad to square, resize, normalise -> NCHW float32."""
    box = fov_bbox(img_bgr)
    if box:
        x, y, w, h = box
        img_bgr = img_bgr[y:y + h, x:x + w]
    h, w = img_bgr.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side, 3), dtype=img_bgr.dtype)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = img_bgr
    size = int(card.get("input_size", 512))
    img = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if card.get("greyscale"):
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rgb = np.stack([g, g, g], axis=-1)
    mean = np.array(card.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.array(card.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
    rgb = (rgb - mean) / std
    return np.transpose(rgb, (2, 0, 1))[None].astype(np.float32)


def grade(img_bgr: np.ndarray, models_dir: Path = MODELS_DIR) -> dict:
    card = model_info(models_dir)
    if card is None:
        return {"available": False, "message": "No DR model installed. See README, step 3."}
    sess = _session(models_dir)
    x = preprocess(img_bgr, card)
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0].reshape(-1)
    kind = card.get("output", "regression")
    if kind == "regression":
        raw = float(out[0])
        g = int(np.clip(np.rint(raw), 0, len(ICDR_GRADES) - 1))
        probs = None
        # 1.0 when the score sits on a whole grade, 0.0 when it is halfway between two
        certainty = float(np.clip(1.0 - 2.0 * abs(raw - g), 0.0, 1.0))
    else:
        logits = out.astype(np.float64)
        e = np.exp(logits - logits.max())
        p = e / e.sum()
        g = int(np.argmax(p))
        raw = float(g)
        probs = [round(float(v), 4) for v in p]
        certainty = float(p[g])
    referable = g >= REFERABLE_FROM_GRADE
    return {
        "available": True,
        "grade": g,
        "grade_label": ICDR_GRADES[g],
        "raw_score": round(raw, 3),
        "probabilities": probs,
        "certainty": round(certainty, 2),
        "referable": referable,
        "borderline": certainty < 0.5,
        "model": {k: card.get(k) for k in ("name", "version", "licence", "source")},
    }
