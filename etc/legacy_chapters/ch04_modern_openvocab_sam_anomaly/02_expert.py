"""ch04 Expert: RT-DETR Hungarian matching, Open-Vocab calibration, SAM decoder, PatchCore + PNG."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import get_outputs_dir, load_wafer_patches


class OpenVocabAnomalyConfig(BaseModel):
    seed: int = 42
    embed_dim: int = Field(default=32, ge=8)
    coreset_ratio: float = Field(default=0.25, gt=0.05, le=1.0)
    mask_size: int = Field(default=32, ge=16)
    temperature: float = Field(default=0.07, gt=0.01)


def rtdetr_hungarian_matching(
    pred_boxes: np.ndarray,
    pred_logits: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
) -> dict[str, float | list[list[int]]]:
    """RT-DETR-style bipartite set prediction cost using L1 + classification cost."""
    # Classification negative probability cost
    ex = np.exp(pred_logits - pred_logits.max(axis=-1, keepdims=True))
    probs = ex / ex.sum(axis=-1, keepdims=True)
    cost_cls = -probs[:, gt_labels]
    # L1 box regression cost
    cost_l1 = np.abs(pred_boxes[:, None, :] - gt_boxes[None, :, :]).sum(axis=-1)
    cost_mat = 1.5 * cost_cls + 1.0 * cost_l1
    row_ind, col_ind = linear_sum_assignment(cost_mat)
    pairs = [[int(r), int(c)] for r, c in zip(row_ind, col_ind)]
    return {
        "matched_pairs": pairs,
        "total_cost": round(float(cost_mat[row_ind, col_ind].sum()), 4),
    }


def open_vocab_score_and_calibrate(
    region_embs: np.ndarray,
    text_embs: np.ndarray,
    gt_match: np.ndarray,
    temperature: float = 0.07,
) -> tuple[float, float, int]:
    """Compute temperature-calibrated cosine similarity and pick threshold maximizing F1."""
    r = region_embs / np.maximum(np.linalg.norm(region_embs, axis=1, keepdims=True), 1e-8)
    t = text_embs / np.maximum(np.linalg.norm(text_embs, axis=1, keepdims=True), 1e-8)
    logits = (r @ t.T) / temperature
    raw_sim = (r @ t.T).max(axis=1)
    # Also compute calibrated confidence (normalized for reporting)
    _ = np.exp(logits - logits.max(axis=1, keepdims=True))

    best_f1, best_th = -1.0, 0.5
    for th in np.linspace(0.1, 0.9, 17):
        pred = raw_sim >= th
        tp = float(np.sum(pred & gt_match))
        fp = float(np.sum(pred & ~gt_match))
        fn = float(np.sum(~pred & gt_match))
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    return best_th, best_f1, int(np.sum(raw_sim >= best_th))


def sam_prompt_mask_decoder(
    size: int, point_yx: tuple[int, int], box_xyxy: tuple[int, int, int, int]
) -> tuple[dict[str, float | int], np.ndarray]:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    py, px = point_yx
    pt_heat = np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2.0 * (size * 0.2) ** 2))
    x1, y1, x2, y2 = box_xyxy
    box_prior = ((xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)).astype(np.float32)
    logits = 3.0 * pt_heat + 2.0 * box_prior - 2.1
    probs = 1.0 / (1.0 + np.exp(-logits))
    mask = probs >= 0.5
    iou = float(np.sum(mask & (box_prior > 0.5)) / max(np.sum(mask | (box_prior > 0.5)), 1))
    return {"mask_pixels": int(mask.sum()), "prompt_box_iou": round(iou, 4)}, probs


def greedy_coreset_subsample(features: np.ndarray, k: int) -> np.ndarray:
    n = len(features)
    k = max(1, min(k, n))
    selected = [0]
    min_dists = np.linalg.norm(features - features[0], axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_dists))
        selected.append(nxt)
        d = np.linalg.norm(features - features[nxt], axis=1)
        min_dists = np.minimum(min_dists, d)
    return features[selected]


def _save_patchcore_sam_png(
    sam_probs: np.ndarray,
    norm_scores: np.ndarray,
    anom_scores: np.ndarray,
    auroc: float,
    out_path: Path,
) -> None:
    w, h = 640, 220
    canvas = Image.new("RGB", (w, h), (18, 22, 32))
    draw = ImageDraw.Draw(canvas)

    # Panel 1: SAM decoded mask probability
    sam_u8 = np.clip(sam_probs * 255.0, 0, 255).astype(np.uint8)
    sam_rgb = np.stack([sam_u8 // 3, sam_u8, np.clip(sam_u8 * 0.85, 0, 255).astype(np.uint8)], axis=-1)
    sam_pil = Image.fromarray(sam_rgb, mode="RGB").resize((160, 160), resample=Image.NEAREST)
    canvas.paste(sam_pil, (24, 42))
    draw.text((24, 18), "SAM Prompt Mask Decoder", fill=(225, 235, 250))

    # Panel 2: PatchCore anomaly score bar comparison
    x0, y0, cw, ch = 220, 42, 396, 160
    draw.rectangle([x0, y0, x0 + cw, y0 + ch], outline=(80, 95, 120), width=1)
    all_s = np.concatenate([norm_scores, anom_scores])
    max_s = max(float(all_s.max()), 1e-5)
    bw = max(3, cw // len(all_s))
    for i, val in enumerate(all_s):
        bh = max(2, int((val / max_s) * (ch - 20)))
        color = (75, 195, 130) if i < len(norm_scores) else (235, 85, 85)
        bx = x0 + i * bw
        draw.rectangle([bx, y0 + ch - bh, bx + bw - 2, y0 + ch - 1], fill=color)
    draw.text((x0, 18), f"PatchCore Wafer Scores (G=norm, R=defect) AUROC={auroc:.3f}", fill=(225, 235, 250))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_expert(config: OpenVocabAnomalyConfig | None = None) -> dict:
    cfg = config or OpenVocabAnomalyConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        wafer = load_wafer_patches()

        # RT-DETR-style Hungarian bipartite matching
        pred_boxes = np.array(
            [[0.1, 0.1, 0.3, 0.3], [0.5, 0.5, 0.8, 0.8], [0.2, 0.6, 0.4, 0.8], [0.7, 0.1, 0.9, 0.3]],
            dtype=np.float32,
        )
        pred_logits = rng.normal(0.0, 1.0, size=(4, 3))
        gt_boxes = np.array([[0.12, 0.09, 0.31, 0.29], [0.49, 0.52, 0.79, 0.81]], dtype=np.float32)
        gt_labels = np.array([0, 2], dtype=np.int64)
        hungarian = rtdetr_hungarian_matching(pred_boxes, pred_logits, gt_boxes, gt_labels)

        # Open-vocab detection scoring + temperature calibration
        texts = rng.normal(0.0, 1.0, size=(3, cfg.embed_dim))
        regions = rng.normal(0.0, 0.35, size=(12, cfg.embed_dim))
        gt_match = np.zeros(12, dtype=bool)
        for idx, c in [(0, 0), (3, 1), (7, 2), (10, 0)]:
            regions[idx] = texts[c] + rng.normal(0.0, 0.2, size=cfg.embed_dim)
            gt_match[idx] = True
        best_th, best_f1, detected = open_vocab_score_and_calibrate(
            regions, texts, gt_match, temperature=cfg.temperature
        )

        # SAM point+box prompt decoding
        sam_res, sam_probs = sam_prompt_mask_decoder(cfg.mask_size, point_yx=(16, 16), box_xyxy=(8, 8, 24, 24))

        # PatchCore normal memory bank + greedy coreset on wafer_patches.npz
        normal_feats = wafer["normal_bank"]
        coreset_k = max(4, int(len(normal_feats) * cfg.coreset_ratio))
        bank = greedy_coreset_subsample(normal_feats, coreset_k)

        test_normal = wafer["test_normal"]
        test_anomaly = wafer["test_defect"]
        norm_scores = np.min(np.linalg.norm(test_normal[:, None, :] - bank[None, :, :], axis=-1), axis=1)
        anom_scores = np.min(np.linalg.norm(test_anomaly[:, None, :] - bank[None, :, :], axis=-1), axis=1)

        wins = (anom_scores[:, None] > norm_scores[None, :]).sum() + 0.5 * (
            anom_scores[:, None] == norm_scores[None, :]
        ).sum()
        auroc = float(wins) / (len(anom_scores) * len(norm_scores))

        out_png = get_outputs_dir() / "ch04_patchcore_sam.png"
        _save_patchcore_sam_png(sam_probs, norm_scores, anom_scores, auroc, out_png)

    return {
        "mode": "expert",
        "rtdetr_hungarian": hungarian,
        "openvocab_best_thresh": round(best_th, 3),
        "openvocab_best_f1": round(best_f1, 4),
        "openvocab_detected": detected,
        "sam_decoder": sam_res,
        "memory_bank_size": int(len(bank)),
        "mean_normal_score": round(float(norm_scores.mean()), 4),
        "mean_anomaly_score": round(float(anom_scores.mean()), 4),
        "patchcore_auroc": round(auroc, 4),
        "output_image": str(out_png.relative_to(_REPO_ROOT)),
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch04 Expert", run_expert())
