"""ch01 Beginner: Frozen backbone feature extractor with linear probing."""

from __future__ import annotations

import numpy as np

from shared.env_config import print_report, seed_everything


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def run_beginner() -> dict:
    seed_everything(42)
    rng = np.random.default_rng(42)
    n_classes = 3
    centers = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    y = rng.integers(0, n_classes, size=90)
    x = centers[y] + rng.normal(0.0, 0.6, size=(90, 3))

    # Frozen pretrained projection (random orthogonal-like embedding)
    backbone_w = rng.normal(0.0, 0.8, size=(3, 8))
    feats = np.maximum(0.0, x @ backbone_w)

    # Linear probe head training
    head_w = np.zeros((8, n_classes))
    y_oh = np.eye(n_classes)[y]
    for _ in range(120):
        probs = _softmax(feats @ head_w)
        grad = feats.T @ (probs - y_oh) / len(x)
        head_w -= 0.5 * grad

    preds = np.argmax(_softmax(feats @ head_w), axis=1)
    acc = float((preds == y).mean())
    return {
        "mode": "beginner",
        "feature_dim": feats.shape[1],
        "probe_accuracy": round(acc, 4),
    }


if __name__ == "__main__":
    print_report("ch01 Beginner", run_beginner())
