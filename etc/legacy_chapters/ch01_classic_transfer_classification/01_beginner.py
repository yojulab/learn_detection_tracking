"""ch01 Beginner: Frozen backbone feature extractor with linear probing on real NPZ data."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_pretrained_backbone_feats


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def run_beginner() -> dict:
    seed_everything(42)
    bundle = load_pretrained_backbone_feats()
    feats = bundle["layer_top"].astype(np.float64)
    y = bundle["labels"].astype(np.int64)
    n_classes = int(y.max()) + 1

    # Linear probe head training on frozen pretrained top features
    head_w = np.zeros((feats.shape[1], n_classes))
    y_oh = np.eye(n_classes)[y]
    for _ in range(150):
        probs = _softmax(feats @ head_w)
        grad = feats.T @ (probs - y_oh) / len(feats)
        head_w -= 0.5 * grad

    preds = np.argmax(_softmax(feats @ head_w), axis=1)
    acc = float((preds == y).mean())
    return {
        "mode": "beginner",
        "num_samples": int(len(y)),
        "feature_dim": int(feats.shape[1]),
        "class_counts": [int((y == c).sum()) for c in range(n_classes)],
        "probe_accuracy": round(acc, 4),
    }


if __name__ == "__main__":
    print_report("ch01 Beginner", run_beginner())
