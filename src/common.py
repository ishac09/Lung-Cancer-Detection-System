"""Shared constants and prediction helpers."""
import json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[1]
CT_CLASSES = ["benign", "malignant", "normal"]
CLINICAL_LEVELS = ["Low", "Medium", "High"]
DISCLAIMER = ("Educational/research demo only — not a medical device and not a "
              "diagnosis. Consult qualified clinicians for any health decision.")

def load_metrics():
    p = BASE / "outputs" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}

def preprocess_ct_image(pil_image, size=(224, 224)):
    """RGB, resize, float array in 0-255 (rescaling layer is inside the model)."""
    img = pil_image.convert("RGB").resize(size)
    return np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)

def top_k(probabilities, labels, k=3):
    order = np.argsort(probabilities)[::-1][:k]
    return [(labels[i], float(probabilities[i])) for i in order]
