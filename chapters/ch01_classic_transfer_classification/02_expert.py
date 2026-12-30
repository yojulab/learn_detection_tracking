"""ch01 Expert: Freeze vs Fine-tune comparison, Confusion Matrix, Macro-F1, and ROC-AUC."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything


class TransferConfig(BaseModel):
    seed: int = 42
    n_samples: int = Field(default=180, ge=30)
    n_classes: int = Field(default=3, ge=2, le=10)
    in_dim: int = Field(default=6, ge=3)
    feat_dim: int = Field(default=12, ge=4)
    epochs: int = Field(default=120, ge=20)
    lr_head: float = Field(default=0.4, gt=0.0)
    lr_backbone: float = Field(default=0.08, gt=0.0)


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def confusion_matrix_and_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> tuple[np.ndarray, float]:
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    f1s = []
    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        prec = tp / max(tp + fp, 1e-8)
        rec = tp / max(tp + fn, 1e-8)
        f1s.append(2.0 * prec * rec / max(prec + rec, 1e-8))
    return cm, float(np.mean(f1s))


def macro_ovr_roc_auc(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float:
    """Rank-based One-vs-Rest Macro ROC-AUC (no sklearn needed)."""
    aucs = []
    for c in range(num_classes):
        pos = probs[y_true == c, c]
        neg = probs[y_true != c, c]
        if len(pos) == 0 or len(neg) == 0:
            continue
        # Mann-Whitney U statistic with tie handling = 0.5
        diff = pos[:, None] - neg[None, :]
        wins = (diff > 0).sum() + 0.5 * (diff == 0).sum()
        aucs.append(float(wins) / (len(pos) * len(neg)))
    return float(np.mean(aucs)) if aucs else 0.5


def train_transfer_mode(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    init_backbone: np.ndarray,
    cfg: TransferConfig,
    fine_tune: bool,
) -> dict:
    w_b = init_backbone.copy()
    w_h = np.zeros((cfg.feat_dim, cfg.n_classes))
    y_oh = np.eye(cfg.n_classes)[y_tr]

    for _ in range(cfg.epochs):
        z = x_tr @ w_b
        h = np.maximum(0.0, z)
        probs = _softmax(h @ w_h)
        d_logits = (probs - y_oh) / len(x_tr)
        g_h = h.T @ d_logits
        w_h -= cfg.lr_head * g_h
        if fine_tune:
            d_h = (d_logits @ w_h.T) * (z > 0.0)
            g_b = x_tr.T @ d_h
            w_b -= cfg.lr_backbone * g_b

    va_probs = _softmax(np.maximum(0.0, x_va @ w_b) @ w_h)
    va_preds = np.argmax(va_probs, axis=1)
    cm, macro_f1 = confusion_matrix_and_macro_f1(y_va, va_preds, cfg.n_classes)
    auc = macro_ovr_roc_auc(y_va, va_probs, cfg.n_classes)
    acc = float((va_preds == y_va).mean())
    return {
        "val_acc": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_roc_auc": round(auc, 4),
        "confusion_matrix": cm.tolist(),
    }


def run_expert(config: TransferConfig | None = None) -> dict:
    cfg = config or TransferConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        centers = rng.normal(0.0, 1.5, size=(cfg.n_classes, cfg.in_dim))
        y = rng.integers(0, cfg.n_classes, size=cfg.n_samples)
        x = centers[y] + rng.normal(0.0, 0.85, size=(cfg.n_samples, cfg.in_dim))
        split = int(cfg.n_samples * 0.7)
        x_tr, y_tr, x_va, y_va = x[:split], y[:split], x[split:], y[split:]
        init_backbone = rng.normal(0.0, 0.4, size=(cfg.in_dim, cfg.feat_dim))

        frozen_res = train_transfer_mode(x_tr, y_tr, x_va, y_va, init_backbone, cfg, fine_tune=False)
        ft_res = train_transfer_mode(x_tr, y_tr, x_va, y_va, init_backbone, cfg, fine_tune=True)

    return {
        "mode": "expert",
        "frozen_probe": frozen_res,
        "fine_tuned": ft_res,
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch01 Expert", run_expert())
