"""ch02 Expert: Selective Search-style proposals, Greedy vs Soft-NMS, U-Net, Grad-CAM + PNG."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import get_outputs_dir, load_industrial_parts_scenes


class DetectionConfig(BaseModel):
    seed: int = 42
    grid_h: int = Field(default=4, ge=2)
    grid_w: int = Field(default=4, ge=2)
    nms_thresh: float = Field(default=0.5, gt=0.0, lt=1.0)
    soft_sigma: float = Field(default=0.5, gt=0.0)
    score_cutoff: float = Field(default=0.2, gt=0.0, lt=1.0)


def selective_search_proposals(image: np.ndarray, tile: int = 8, color_tol: float = 0.22) -> np.ndarray:
    """Superpixel-grid merging Selective Search-style region proposals (no OpenCV needed)."""
    h, w, _ = image.shape
    gh, gw = h // tile, w // tile
    # Compute mean RGB color of each superpixel cell
    cell_colors = np.zeros((gh, gw, 3), dtype=np.float32)
    for r in range(gh):
        for c in range(gw):
            cell_colors[r, c] = image[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile].mean(axis=(0, 1))

    bg_color = np.median(cell_colors.reshape(-1, 3), axis=0)
    fg = np.linalg.norm(cell_colors - bg_color, axis=-1) > color_tol

    # Connected component merging over 4-neighbors
    visited = np.zeros((gh, gw), dtype=bool)
    proposals: list[list[float]] = []
    for r in range(gh):
        for c in range(gw):
            if not fg[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            min_r = max_r = r
            min_c = max_c = c
            ref_color = cell_colors[r, c]
            while stack:
                cr, cc = stack.pop()
                min_r, max_r = min(min_r, cr), max(max_r, cr)
                min_c, max_c = min(min_c, cc), max(max_c, cc)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < gh and 0 <= nc < gw and fg[nr, nc] and not visited[nr, nc]:
                        if float(np.linalg.norm(cell_colors[nr, nc] - ref_color)) < 0.35:
                            visited[nr, nc] = True
                            stack.append((nr, nc))
            proposals.append([
                float(min_c * tile),
                float(min_r * tile),
                float((max_c + 1) * tile),
                float((max_r + 1) * tile),
            ])
    if not proposals:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(proposals, dtype=np.float32)


def generate_anchors(grid_h: int, grid_w: int, stride: int = 16, sizes: tuple[int, ...] = (16, 32)) -> np.ndarray:
    anchors = []
    for y in range(grid_h):
        for x in range(grid_w):
            cx, cy = (x + 0.5) * stride, (y + 0.5) * stride
            for s in sizes:
                anchors.append([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2])
    return np.asarray(anchors, dtype=np.float32)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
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


def unet_skip_fusion_and_losses(gt_mask: np.ndarray, seed: int) -> tuple[list[int], float, float, np.ndarray]:
    """Minimal U-Net encoder->bottleneck->skip-concat decoder forward + Dice/IoU loss."""
    rng = np.random.default_rng(seed)
    enc1 = rng.random((1, 8, 16, 16), dtype=np.float32)
    enc2 = enc1[:, :, ::2, ::2]
    up = np.repeat(np.repeat(enc2, 2, axis=2), 2, axis=3)
    fused = np.concatenate([enc1, up], axis=1)

    gt = gt_mask.astype(np.float32)
    pred_prob = np.clip(gt * 0.85 + rng.uniform(0.0, 0.2, size=gt.shape), 0.0, 1.0)
    dice = (2.0 * np.sum(gt * pred_prob) + 1e-5) / (np.sum(gt) + np.sum(pred_prob) + 1e-5)
    iou = (np.sum(gt * pred_prob) + 1e-5) / (np.sum(gt + pred_prob - gt * pred_prob) + 1e-5)
    return list(fused.shape), float(1.0 - dice), float(1.0 - iou), pred_prob


def grad_cam_heatmap(feature_maps: np.ndarray, class_grads: np.ndarray) -> np.ndarray:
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


def _save_gradcam_unet_png(
    scene: np.ndarray,
    proposals: np.ndarray,
    gt_boxes: np.ndarray,
    unet_prob: np.ndarray,
    cam: np.ndarray,
    out_path: Path,
) -> None:
    w, h = 640, 220
    canvas = Image.new("RGB", (w, h), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)

    # Panel 1: Scene + Selective Search proposals (yellow) + GT boxes (green)
    sc_u8 = np.clip(scene * 255.0, 0, 255).astype(np.uint8)
    sc_pil = Image.fromarray(sc_u8, mode="RGB").resize((160, 160), resample=Image.NEAREST)
    d_sc = ImageDraw.Draw(sc_pil)
    scale = 160.0 / scene.shape[0]
    for box in proposals:
        d_sc.rectangle([b * scale for b in box], outline=(245, 200, 60), width=2)
    for box in gt_boxes:
        d_sc.rectangle([b * scale for b in box], outline=(70, 230, 130), width=1)
    canvas.paste(sc_pil, (24, 42))
    draw.text((24, 18), "Scene + Proposals (Y) / GT (G)", fill=(225, 235, 250))

    # Panel 2: U-Net predicted mask
    mask_u8 = np.clip(unet_prob * 255.0, 0, 255).astype(np.uint8)
    mask_pil = Image.fromarray(mask_u8, mode="L").resize((160, 160), resample=Image.NEAREST).convert("RGB")
    canvas.paste(mask_pil, (240, 42))
    draw.text((240, 18), "U-Net Predicted Mask", fill=(225, 235, 250))

    # Panel 3: Grad-CAM heatmap
    cam_u8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    cam_rgb = np.stack([cam_u8, np.clip(cam_u8 * 0.65, 0, 255).astype(np.uint8), 255 - cam_u8], axis=-1)
    cam_pil = Image.fromarray(cam_rgb, mode="RGB").resize((160, 160), resample=Image.BILINEAR)
    canvas.paste(cam_pil, (456, 42))
    draw.text((456, 18), "Grad-CAM Heatmap", fill=(225, 235, 250))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_expert(config: DetectionConfig | None = None) -> dict:
    cfg = config or DetectionConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        images, masks, gt_payload = load_industrial_parts_scenes()
        scene0 = images[0]
        mask0 = masks[0]
        gt_boxes0 = np.asarray([obj["bbox_xyxy"] for obj in gt_payload["scenes"][0]["objects"]], dtype=np.float32)

        proposals = selective_search_proposals(scene0, tile=8)
        anchors = generate_anchors(cfg.grid_h, cfg.grid_w)

        boxes = np.array(
            [
                [10, 10, 50, 50],
                [14, 14, 54, 54],
                [80, 80, 120, 120],
                [20, 80, 60, 120],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.95, 0.88, 0.82, 0.75], dtype=np.float32)
        eval_gt = np.array([[10, 10, 50, 50], [80, 80, 120, 120], [160, 160, 200, 200]], dtype=np.float32)

        keep_greedy = greedy_nms(boxes, scores, cfg.nms_thresh)
        keep_soft = gaussian_soft_nms(boxes, scores, cfg.soft_sigma, cfg.score_cutoff)
        fused_shape, dice_loss, iou_loss, unet_prob = unet_skip_fusion_and_losses(mask0, cfg.seed)

        fmap = rng.normal(0.5, 0.5, size=(6, 8, 8))
        grads = rng.normal(0.2, 0.3, size=(6, 8, 8))
        cam = grad_cam_heatmap(fmap, grads)
        err_stats = categorize_errors(boxes[keep_greedy], eval_gt, iou_thresh=0.5)

        out_png = get_outputs_dir() / "ch02_gradcam_unet.png"
        _save_gradcam_unet_png(scene0, proposals, gt_boxes0, unet_prob, cam, out_png)

    return {
        "mode": "expert",
        "num_scenes": int(len(images)),
        "selective_search_proposals": int(len(proposals)),
        "anchor_count": int(len(anchors)),
        "greedy_nms_kept": keep_greedy,
        "soft_nms_kept": keep_soft,
        "unet_fused_shape": fused_shape,
        "dice_loss": round(dice_loss, 4),
        "iou_loss": round(iou_loss, 4),
        "gradcam_max": round(float(cam.max()), 4),
        "gradcam_mean": round(float(cam.mean()), 4),
        "error_breakdown": err_stats,
        "output_image": str(out_png.relative_to(_REPO_ROOT)),
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch02 Expert", run_expert())
