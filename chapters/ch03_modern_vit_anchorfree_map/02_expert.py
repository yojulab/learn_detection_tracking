"""ch03 Expert: DINOv2 patch alignment, Swin W-MSA, timm spec selector, FPN/Centerness, COCO mAP."""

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
from shared.lecture_data import get_outputs_dir, load_industrial_parts_scenes


class ModernDetConfig(BaseModel):
    seed: int = 42
    backbone_name: str = Field(default="swin_tiny_patch4_window4")
    img_size: int = Field(default=32, ge=16)
    patch_size: int = Field(default=8, ge=4)
    embed_dim: int = Field(default=32, ge=8)
    window_size: int = Field(default=2, ge=2)
    num_classes: int = Field(default=4, ge=2)


# Minimal offline timm-style backbone spec registry
TIMM_BACKBONE_SPECS: dict[str, dict[str, int | str]] = {
    "vit_tiny_patch8": {"embed_dim": 192, "depth": 12, "heads": 3, "params_m": 6},
    "swin_tiny_patch4_window4": {"embed_dim": 96, "depth": 12, "heads": 3, "params_m": 28},
    "convnext_small": {"embed_dim": 96, "depth": 27, "heads": 0, "params_m": 50},
    "dinov2_vits14": {"embed_dim": 384, "depth": 12, "heads": 6, "params_m": 22},
}


def select_timm_backbone(name: str) -> dict[str, int | str]:
    if name not in TIMM_BACKBONE_SPECS:
        raise ValueError(f"Unknown backbone {name!r}; available={sorted(TIMM_BACKBONE_SPECS)}")
    return {"name": name, **TIMM_BACKBONE_SPECS[name]}


def swin_window_attention(
    grid_tokens: np.ndarray,
    window_size: int,
    shift: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Swin-style windowed / shifted-window multi-head self-attention (W-MSA / SW-MSA)."""
    gh, gw, d = grid_tokens.shape
    x = np.roll(grid_tokens, shift=(-window_size // 2, -window_size // 2), axis=(0, 1)) if shift else grid_tokens
    wq = rng.normal(0.0, 1.0 / np.sqrt(d), (d, d))
    wk = rng.normal(0.0, 1.0 / np.sqrt(d), (d, d))
    wv = rng.normal(0.0, 1.0 / np.sqrt(d), (d, d))

    out = np.zeros_like(x)
    for r in range(0, gh, window_size):
        for c in range(0, gw, window_size):
            win = x[r : r + window_size, c : c + window_size].reshape(-1, d)
            q, k, v = win @ wq, win @ wk, win @ wv
            scores = (q @ k.T) / np.sqrt(float(d))
            scores -= scores.max(axis=-1, keepdims=True)
            attn = np.exp(scores)
            attn /= attn.sum(axis=-1, keepdims=True)
            out[r : r + window_size, c : c + window_size] = (attn @ v).reshape(window_size, window_size, d)

    if shift:
        out = np.roll(out, shift=(window_size // 2, window_size // 2), axis=(0, 1))
    return out


def dinov2_patch_alignment_loss(
    student_tokens: np.ndarray,
    teacher_tokens: np.ndarray,
    temp_s: float = 0.2,
    temp_t: float = 0.1,
) -> float:
    """DINOv2-style self-distillation cross-entropy loss with teacher centering."""
    t_centered = teacher_tokens - teacher_tokens.mean(axis=0, keepdims=True)
    t_logits = t_centered / temp_t
    t_probs = np.exp(t_logits - t_logits.max(axis=-1, keepdims=True))
    t_probs /= t_probs.sum(axis=-1, keepdims=True)

    s_logits = student_tokens / temp_s
    s_probs = np.exp(s_logits - s_logits.max(axis=-1, keepdims=True))
    s_probs /= s_probs.sum(axis=-1, keepdims=True)
    loss = -np.mean(np.sum(t_probs * np.log(np.clip(s_probs, 1e-8, 1.0)), axis=-1))
    return float(loss)


def vit_forward_and_clip(scene: np.ndarray, seed: int, cfg: ModernDetConfig) -> tuple[list[int], list[float], np.ndarray]:
    rng = np.random.default_rng(seed)
    n_grid = cfg.img_size // cfg.patch_size
    img = scene[:: scene.shape[0] // cfg.img_size, :: scene.shape[1] // cfg.img_size, :]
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
    grid_tokens = out[1:].reshape(n_grid, n_grid, cfg.embed_dim)
    return list(out.shape), [round(float(p), 4) for p in probs], grid_tokens


def fpn_top_down_and_centerness(seed: int) -> tuple[list[int], float]:
    rng = np.random.default_rng(seed)
    c3 = rng.normal(size=(16, 16, 16))
    c4 = rng.normal(size=(16, 8, 8))
    c5 = rng.normal(size=(16, 4, 4))
    p5 = c5
    p4 = c4 + np.repeat(np.repeat(p5, 2, axis=1), 2, axis=2)
    p3 = c3 + np.repeat(np.repeat(p4, 2, axis=1), 2, axis=2)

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
    recall_pts = np.linspace(0.0, 1.0, 101)
    ap_vals = [float(prec[rec >= r].max()) if np.any(rec >= r) else 0.0 for r in recall_pts]
    return float(np.mean(ap_vals))


def run_expert(config: ModernDetConfig | None = None) -> dict:
    cfg = config or ModernDetConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        images, _, gt_payload = load_industrial_parts_scenes()
        backbone_spec = select_timm_backbone(cfg.backbone_name)

        vit_shape, clip_probs, grid_tokens = vit_forward_and_clip(images[0], cfg.seed, cfg)
        w_msa_out = swin_window_attention(grid_tokens, cfg.window_size, shift=False, rng=rng)
        sw_msa_out = swin_window_attention(grid_tokens, cfg.window_size, shift=True, rng=rng)

        # DINOv2 self-distillation patch alignment (EMA teacher vs slightly perturbed student)
        student_tokens = grid_tokens.reshape(-1, cfg.embed_dim)
        teacher_tokens = student_tokens + rng.normal(0.0, 0.03, size=student_tokens.shape)
        dino_loss = dinov2_patch_alignment_loss(student_tokens, teacher_tokens)

        p3_shape, centerness = fpn_top_down_and_centerness(cfg.seed)

        # Evaluate 101-point COCO mAP@50 & mAP@50:95 across scene 0 GT boxes
        gt_boxes = np.asarray([o["bbox_xyxy"] for o in gt_payload["scenes"][0]["objects"]], dtype=np.float32)
        pred_boxes = np.vstack([
            gt_boxes + np.array([[0.5, 0.5, -0.5, -0.5]], dtype=np.float32),
            np.array([[2.0, 2.0, 10.0, 10.0]], dtype=np.float32),  # FP
        ])
        pred_scores = np.array([0.96, 0.91, 0.45][: len(pred_boxes)], dtype=np.float32)
        if len(pred_scores) < len(pred_boxes):
            pred_scores = np.array([0.96, 0.91, 0.87, 0.45][: len(pred_boxes)], dtype=np.float32)

        thresholds = np.linspace(0.50, 0.95, 10)
        aps = [compute_ap_101(pred_boxes, pred_scores, gt_boxes, float(t)) for t in thresholds]

    out_path = get_outputs_dir() / "ch03_vit_map.json"
    report = {
        "mode": "expert",
        "backbone_spec": backbone_spec,
        "vit_seq_shape": vit_shape,
        "swin_w_msa_shape": list(w_msa_out.shape),
        "swin_sw_msa_norm": round(float(np.linalg.norm(sw_msa_out)), 4),
        "dinov2_alignment_loss": round(dino_loss, 4),
        "clip_probs": clip_probs,
        "fpn_p3_shape": p3_shape,
        "fcos_centerness": centerness,
        "map_50": round(aps[0], 4),
        "map_50_95": round(float(np.mean(aps)), 4),
        "output_file": str(out_path.relative_to(_REPO_ROOT)),
        "latency_ms": round(timer.elapsed_ms, 3),
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print_report("ch03 Expert", run_expert())
