"""ch02 Beginner: IoU matrix, Greedy NMS, and Dice loss on real scene masks."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_industrial_parts_scenes


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_b = (box[2] - box[0]) * (box[3] - box[1])
    area_bs = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_b + area_bs - inter, 1e-8)


def _greedy_nms(boxes: np.ndarray, scores: np.ndarray, thresh: float = 0.5) -> list[int]:
    order = list(np.argsort(scores)[::-1])
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        ious = _iou(boxes[i], boxes[order])
        order = [idx for idx, val in zip(order, ious) if val <= thresh]
    return keep


def run_beginner() -> dict:
    seed_everything(42)
    images, masks, gt = load_industrial_parts_scenes()
    boxes = np.array(
        [[10, 10, 50, 50], [12, 12, 52, 52], [100, 100, 140, 140]], dtype=np.float32
    )
    scores = np.array([0.92, 0.85, 0.78], dtype=np.float32)
    keep = _greedy_nms(boxes, scores, thresh=0.5)

    gt_mask = masks[0].astype(np.float32)
    pred_mask = np.roll(gt_mask, shift=1, axis=0)
    dice = (2.0 * np.sum(gt_mask * pred_mask)) / (np.sum(gt_mask) + np.sum(pred_mask) + 1e-8)
    return {
        "mode": "beginner",
        "num_scenes": int(len(images)),
        "scene0_gt_objects": len(gt["scenes"][0]["objects"]),
        "nms_kept_indices": keep,
        "dice_score": round(float(dice), 4),
        "dice_loss": round(float(1.0 - dice), 4),
    }


if __name__ == "__main__":
    print_report("ch02 Beginner", run_beginner())
