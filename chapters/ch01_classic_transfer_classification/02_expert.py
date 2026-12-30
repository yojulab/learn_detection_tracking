"""ch01 Expert: Freeze vs Partial Unfreeze vs Full Fine-tune, CM, Macro-F1, OvR ROC-AUC + JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import get_outputs_dir, load_pretrained_backbone_feats


class TransferConfig(BaseModel):
    seed: int = 42
    epochs: int = Field(default=140, ge=20)
    lr_head: float = Field(default=0.4, gt=0.0)
    lr_top: float = Field(default=0.12, gt=0.0)
    lr_mid: float = Field(default=0.04, gt=0.0)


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
        diff = pos[:, None] - neg[None, :]
        wins = (diff > 0).sum() + 0.5 * (diff == 0).sum()
        aucs.append(float(wins) / (len(pos) * len(neg)))
    return float(np.mean(aucs)) if aucs else 0.5


def train_transfer_mode(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    w_mid_init: np.ndarray,
    w_top_init: np.ndarray,
    n_classes: int,
    cfg: TransferConfig,
    mode: str,
) -> dict:
    """Train under mode in {'freeze', 'partial_unfreeze', 'full_finetune'}."""
    w_mid = w_mid_init.copy()
    w_top = w_top_init.copy()
    w_head = np.zeros((w_top.shape[1], n_classes), dtype=np.float64)
    y_oh = np.eye(n_classes)[y_tr]

    for _ in range(cfg.epochs):
        z1 = x_tr @ w_mid
        h1 = np.maximum(0.0, z1)
        z2 = h1 @ w_top
        h2 = np.maximum(0.0, z2)
        probs = _softmax(h2 @ w_head)

        d_logits = (probs - y_oh) / len(x_tr)
        g_head = h2.T @ d_logits
        d_h2 = (d_logits @ w_head.T) * (z2 > 0.0)
        g_top = h1.T @ d_h2
        d_h1 = (d_h2 @ w_top.T) * (z1 > 0.0)
        g_mid = x_tr.T @ d_h1

        w_head -= cfg.lr_head * g_head
        if mode in ("partial_unfreeze", "full_finetune"):
            w_top -= cfg.lr_top * g_top
        if mode == "full_finetune":
            w_mid -= cfg.lr_mid * g_mid

    va_h1 = np.maximum(0.0, x_va @ w_mid)
    va_h2 = np.maximum(0.0, va_h1 @ w_top)
    va_probs = _softmax(va_h2 @ w_head)
    va_preds = np.argmax(va_probs, axis=1)
    cm, macro_f1 = confusion_matrix_and_macro_f1(y_va, va_preds, n_classes)
    auc = macro_ovr_roc_auc(y_va, va_probs, n_classes)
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
    with measure_latency() as timer:
        bundle = load_pretrained_backbone_feats()
        x = bundle["raw_inputs"].astype(np.float64)
        y = bundle["labels"].astype(np.int64)
        w_mid_init = bundle["init_w_mid"].astype(np.float64)
        w_top_init = bundle["init_w_top"].astype(np.float64)
        class_names = [str(c) for c in bundle["class_names"].tolist()]
        n_classes = len(class_names)

        split = int(len(x) * 0.7)
        x_tr, y_tr, x_va, y_va = x[:split], y[:split], x[split:], y[split:]

        frozen_res = train_transfer_mode(
            x_tr, y_tr, x_va, y_va, w_mid_init, w_top_init, n_classes, cfg, mode="freeze"
        )
        partial_res = train_transfer_mode(
            x_tr, y_tr, x_va, y_va, w_mid_init, w_top_init, n_classes, cfg, mode="partial_unfreeze"
        )
        ft_res = train_transfer_mode(
            x_tr, y_tr, x_va, y_va, w_mid_init, w_top_init, n_classes, cfg, mode="full_finetune"
        )

    out_path = get_outputs_dir() / "ch01_transfer_report.json"
    report = {
        "mode": "expert",
        "dataset": "data/features/pretrained_backbone_feats.npz",
        "class_names": class_names,
        "train_class_counts": [int((y_tr == c).sum()) for c in range(n_classes)],
        "val_class_counts": [int((y_va == c).sum()) for c in range(n_classes)],
        "frozen_probe": frozen_res,
        "partial_unfreeze": partial_res,
        "fine_tuned": ft_res,
        "output_file": str(out_path.relative_to(_REPO_ROOT)),
        "latency_ms": round(timer.elapsed_ms, 3),
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print_report("ch01 Expert", run_expert())
