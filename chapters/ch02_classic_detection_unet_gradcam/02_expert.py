"""ch02 Expert: Anchors, Greedy vs Gaussian Soft-NMS, U-Net skip fusion, Grad-CAM, FP/FN analysis."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything


class DetectionConfig(BaseModel):
    seed: int = 42
    grid_h: int = Field(default=4, ge=2)
    grid_w: int = Field(default=4, ge=2)
    nms_thresh: float = Field(default=0.5, gt=0.0, lt=1.0)
    soft_sigma: float = Field(default=0.5, gt=0.0)
    score_cutoff: float = Field(default=0.2, gt=0.0, lt=1.0)


def generate_anchors(grid_h: int, grid_w: int, stride: int = 16, sizes: tuple[int, ...] = (16, 32)) -> np.ndarray:
    anchors = []
    for y in range(grid_h):
        for x in range(grid_w):
            cx, cy = (x + 0.5) * stride, (y + 0.5) * stride
            for s in sizes:
                anchors.append([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2])
    return np.asarray(anchors, dtype=np.float32)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-8)


def greedy_nms(boxes: np.ndarray, scores: np.ndarray, thresh: float) -> list[int]:
    order = list(np.argsort(scores)[::-1])
    keep: list[int] = []
    mat = iou_matrix(boxes, boxes)
    while order:
        i = order.pop(0)
        keep.append(int(i))
        order = [j for j in order if mat[i, j] <= thresh]
    return keep


def gaussian_soft_nms(boxes: np.ndarray, scores: np.ndarray, sigma: float, cutoff: float) -> list[int]:
    s = scores.astype(np.float32).copy()
    remaining = list(range(len(boxes)))
    keep: list[int] = []
    mat = iou_matrix(boxes, boxes)
    while remaining:
        best = max(remaining, key=lambda idx: s[idx])
        remaining.remove(best)
        if s[best] < cutoff:
            break
        keep.append(int(best))
        for j in remaining:
            s[j] *= float(np.exp(-(mat[best, j] ** 2) / sigma))
    return keep


def unet_skip_fusion_and_losses(seed: int) -> tuple[list[int], float, float]:
    """Minimal U-Net encoder->bottleneck->skip-concat decoder forward + Dice/IoU loss."""
    rng = np.random.default_rng(seed)
    enc1 = rng.random((1, 8, 16, 16), dtype=np.float32)
    enc2 = enc1[:, :, ::2, ::2]  # downsample
    up = np.repeat(np.repeat(enc2, 2, axis=2), 2, axis=3)  # nearest upsample
    fused = np.concatenate([enc1, up], axis=1)  # skip connection concat

    gt = np.zeros((16, 16), dtype=np.float32)
    gt[3:13, 4:12] = 1.0
    pred_prob = np.clip(gt * 0.8 + rng.uniform(0.0, 0.25, size=(16, 16)), 0.0, 1.0)
    dice = (2.0 * np.sum(gt * pred_prob) + 1e-5) / (np.sum(gt) + np.sum(pred_prob) + 1e-5)
    iou = (np.sum(gt * pred_prob) + 1e-5) / (np.sum(gt + pred_prob - gt * pred_prob) + 1e-5)
    return list(fused.shape), float(1.0 - dice), float(1.0 - iou)


def grad_cam_heatmap(feature_maps: np.ndarray, class_grads: np.ndarray) -> np.ndarray:
    """Compute ReLU(sum_c alpha_c * A_c) normalized to [0, 1]."""
    weights = class_grads.mean(axis=(1, 2), keepdims=True)
    cam = np.maximum(0.0, np.sum(weights * feature_maps, axis=0))
    return cam / max(float(cam.max()), 1e-8)


def categorize_errors(pred_boxes: np.ndarray, gt_boxes: np.ndarray, iou_thresh: float = 0.5) -> dict[str, int]:
    mat = iou_matrix(pred_boxes, gt_boxes)
    tp = fp = 0
    matched_gt: set[int] = set()
    for i in range(len(pred_boxes)):
        j = int(np.argmax(mat[i]))
        if mat[i, j] >= iou_thresh and j not in matched_gt:
            tp += 1
            matched_gt.add(j)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    return {"tp": tp, "fp": fp, "fn": fn}


def run_expert(config: DetectionConfig | None = None) -> dict:
    cfg = config or DetectionConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        anchors = generate_anchors(cfg.grid_h, cfg.grid_w)
        boxes = np.array(
            [
                [10, 10, 50, 50],
                [14, 14, 54, 54],  # crowded overlap object
                [80, 80, 120, 120],
                [20, 80, 60, 120],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.95, 0.88, 0.82, 0.75], dtype=np.float32)
        gt = np.array([[10, 10, 50, 50], [80, 80, 120, 120], [160, 160, 200, 200]], dtype=np.float32)

        keep_greedy = greedy_nms(boxes, scores, cfg.nms_thresh)
        keep_soft = gaussian_soft_nms(boxes, scores, cfg.soft_sigma, cfg.score_cutoff)
        fused_shape, dice_loss, iou_loss = unet_skip_fusion_and_losses(cfg.seed)

        fmap = rng.normal(0.5, 0.5, size=(6, 8, 8))
        grads = rng.normal(0.2, 0.3, size=(6, 8, 8))
        cam = grad_cam_heatmap(fmap, grads)
        err_stats = categorize_errors(boxes[keep_greedy], gt, iou_thresh=0.5)

    return {
        "mode": "expert",
        "anchor_count": int(len(anchors)),
        "greedy_nms_kept": keep_greedy,
        "soft_nms_kept": keep_soft,
        "unet_fused_shape": fused_shape,
        "dice_loss": round(dice_loss, 4),
        "iou_loss": round(iou_loss, 4),
        "gradcam_max": round(float(cam.max()), 4),
        "gradcam_mean": round(float(cam.mean()), 4),
        "error_breakdown": err_stats,
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch02 Expert", run_expert())
