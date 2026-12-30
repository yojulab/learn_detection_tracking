"""ch03 Expert: ViT+CLIP zero-shot, FPN top-down fusion, Anchor-free centerness, COCO mAP@50:95."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything


class ModernDetConfig(BaseModel):
    seed: int = 42
    img_size: int = Field(default=32, ge=16)
    patch_size: int = Field(default=8, ge=4)
    embed_dim: int = Field(default=32, ge=8)
    num_classes: int = Field(default=4, ge=2)


def vit_forward_and_clip(seed: int, cfg: ModernDetConfig) -> tuple[list[int], list[float]]:
    rng = np.random.default_rng(seed)
    n_grid = cfg.img_size // cfg.patch_size
    img = rng.normal(0.0, 1.0, size=(cfg.img_size, cfg.img_size, 3))
    patches = (
        img.reshape(n_grid, cfg.patch_size, n_grid, cfg.patch_size, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(n_grid * n_grid, -1)
    )
    w_patch = rng.normal(0.0, 0.1, size=(patches.shape[1], cfg.embed_dim))
    tok = patches @ w_patch
    cls_tok = rng.normal(0.0, 0.1, size=(1, cfg.embed_dim))
    pos = rng.normal(0.0, 0.05, size=(1 + len(tok), cfg.embed_dim))
    seq = np.vstack([cls_tok, tok]) + pos

    # Single self-attention encoder layer over tokens
    wq = rng.normal(0.0, 0.2, (cfg.embed_dim, cfg.embed_dim))
    wk = rng.normal(0.0, 0.2, (cfg.embed_dim, cfg.embed_dim))
    wv = rng.normal(0.0, 0.2, (cfg.embed_dim, cfg.embed_dim))
    q, k, v = seq @ wq, seq @ wk, seq @ wv
    sc = (q @ k.T) / np.sqrt(cfg.embed_dim)
    ex = np.exp(sc - sc.max(axis=-1, keepdims=True))
    out = seq + (ex / ex.sum(axis=-1, keepdims=True)) @ v

    img_emb = out[0] / max(float(np.linalg.norm(out[0])), 1e-8)
    text_embs = rng.normal(0.0, 1.0, size=(cfg.num_classes, cfg.embed_dim))
    text_embs /= np.maximum(np.linalg.norm(text_embs, axis=1, keepdims=True), 1e-8)
    sims = (text_embs @ img_emb) * 8.0
    ex_s = np.exp(sims - sims.max())
    probs = (ex_s / ex_s.sum()).tolist()
    return list(out.shape), [round(float(p), 4) for p in probs]


def fpn_top_down_and_centerness(seed: int) -> tuple[list[int], float]:
    rng = np.random.default_rng(seed)
    c3 = rng.normal(size=(16, 16, 16))
    c4 = rng.normal(size=(16, 8, 8))
    c5 = rng.normal(size=(16, 4, 4))
    p5 = c5
    p4 = c4 + np.repeat(np.repeat(p5, 2, axis=1), 2, axis=2)
    p3 = c3 + np.repeat(np.repeat(p4, 2, axis=1), 2, axis=2)

    # FCOS-style center-ness for a sample box at location (x, y)
    l_dist, r_dist, t_dist, b_dist = 12.0, 16.0, 10.0, 14.0
    centerness = np.sqrt((min(l_dist, r_dist) / max(l_dist, r_dist)) * (min(t_dist, b_dist) / max(t_dist, b_dist)))
    return list(p3.shape), round(float(centerness), 4)


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    ab = (box[2] - box[0]) * (box[3] - box[1])
    abs_ = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(ab + abs_ - inter, 1e-8)


def compute_ap_101(
    pred_boxes: np.ndarray, pred_scores: np.ndarray, gt_boxes: np.ndarray, iou_thresh: float
) -> float:
    """COCO 101-point interpolated Average Precision."""
    order = np.argsort(pred_scores)[::-1]
    preds = pred_boxes[order]
    matched = np.zeros(len(gt_boxes), dtype=bool)
    tp = np.zeros(len(preds))
    fp = np.zeros(len(preds))

    for i, pbox in enumerate(preds):
        ious = _iou(pbox, gt_boxes)
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_thresh and not matched[best_j]:
            tp[i] = 1.0
            matched[best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / max(len(gt_boxes), 1)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-8)

    # Enforce monotone precision envelope
    recall_pts = np.linspace(0.0, 1.0, 101)
    ap_vals = [float(prec[rec >= r].max()) if np.any(rec >= r) else 0.0 for r in recall_pts]
    return float(np.mean(ap_vals))


def run_expert(config: ModernDetConfig | None = None) -> dict:
    cfg = config or ModernDetConfig()
    seed_everything(cfg.seed)
    with measure_latency() as timer:
        vit_shape, clip_probs = vit_forward_and_clip(cfg.seed, cfg)
        p3_shape, centerness = fpn_top_down_and_centerness(cfg.seed)

        gt_boxes = np.array(
            [[10, 10, 50, 50], [70, 20, 110, 60], [20, 80, 60, 120]], dtype=np.float32
        )
        pred_boxes = np.array(
            [
                [11, 10, 50, 49],
                [72, 22, 110, 59],
                [180, 180, 220, 220],  # FP
                [21, 82, 58, 119],
            ],
            dtype=np.float32,
        )
        pred_scores = np.array([0.96, 0.91, 0.55, 0.84], dtype=np.float32)

        thresholds = np.linspace(0.50, 0.95, 10)
        aps = [compute_ap_101(pred_boxes, pred_scores, gt_boxes, float(t)) for t in thresholds]

    return {
        "mode": "expert",
        "vit_seq_shape": vit_shape,
        "clip_probs": clip_probs,
        "fpn_p3_shape": p3_shape,
        "fcos_centerness": centerness,
        "map_50": round(aps[0], 4),
        "map_50_95": round(float(np.mean(aps)), 4),
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch03 Expert", run_expert())
