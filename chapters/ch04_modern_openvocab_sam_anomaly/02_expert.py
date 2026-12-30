"""ch04 Expert: Open-Vocab scoring+calibration, SAM prompt mask decoding, PatchCore coreset anomaly."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything


class OpenVocabAnomalyConfig(BaseModel):
    seed: int = 42
    embed_dim: int = Field(default=32, ge=8)
    num_normal_patches: int = Field(default=80, ge=20)
    coreset_ratio: float = Field(default=0.25, gt=0.05, le=1.0)
    mask_size: int = Field(default=32, ge=16)


def open_vocab_score_and_calibrate(
    region_embs: np.ndarray, text_embs: np.ndarray, gt_match: np.ndarray
) -> tuple[float, float, int]:
    """Compute cosine similarity matrix and pick threshold maximizing F1."""
    r = region_embs / np.maximum(np.linalg.norm(region_embs, axis=1, keepdims=True), 1e-8)
    t = text_embs / np.maximum(np.linalg.norm(text_embs, axis=1, keepdims=True), 1e-8)
    sim = (r @ t.T).max(axis=1)

    best_f1, best_th = -1.0, 0.5
    for th in np.linspace(0.1, 0.9, 17):
        pred = sim >= th
        tp = float(np.sum(pred & gt_match))
        fp = float(np.sum(pred & ~gt_match))
        fn = float(np.sum(~pred & gt_match))
        f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    return best_th, best_f1, int(np.sum(sim >= best_th))


def sam_prompt_mask_decoder(
    size: int, point_yx: tuple[int, int], box_xyxy: tuple[int, int, int, int]
) -> dict[str, float | int]:
    """Decode combined point+box prompt into a soft mask and evaluate IoU against box core."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    py, px = point_yx
    pt_heat = np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2.0 * (size * 0.2) ** 2))
    x1, y1, x2, y2 = box_xyxy
    box_prior = ((xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)).astype(np.float32)
    logits = 3.0 * pt_heat + 2.0 * box_prior - 2.1
    probs = 1.0 / (1.0 + np.exp(-logits))
    mask = probs >= 0.5
    iou = float(np.sum(mask & (box_prior > 0.5)) / max(np.sum(mask | (box_prior > 0.5)), 1))
    return {"mask_pixels": int(mask.sum()), "prompt_box_iou": round(iou, 4)}


def greedy_coreset_subsample(features: np.ndarray, k: int) -> np.ndarray:
    """Farthest-point greedy coreset selection used in PatchCore memory bank compression."""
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


def run_expert(config: OpenVocabAnomalyConfig | None = None) -> dict:
    cfg = config or OpenVocabAnomalyConfig()
    seed_everything(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with measure_latency() as timer:
        # Open-vocab detection scoring + calibration
        texts = rng.normal(0.0, 1.0, size=(3, cfg.embed_dim))
        regions = rng.normal(0.0, 0.35, size=(12, cfg.embed_dim))
        gt_match = np.zeros(12, dtype=bool)
        for idx, c in [(0, 0), (3, 1), (7, 2), (10, 0)]:
            regions[idx] = texts[c] + rng.normal(0.0, 0.2, size=cfg.embed_dim)
            gt_match[idx] = True
        best_th, best_f1, detected = open_vocab_score_and_calibrate(regions, texts, gt_match)

        # SAM point+box prompt decoding
        sam_res = sam_prompt_mask_decoder(cfg.mask_size, point_yx=(16, 16), box_xyxy=(8, 8, 24, 24))

        # PatchCore normal memory bank + greedy coreset
        normal_feats = rng.normal(0.0, 0.3, size=(cfg.num_normal_patches, 16))
        coreset_k = max(4, int(cfg.num_normal_patches * cfg.coreset_ratio))
        bank = greedy_coreset_subsample(normal_feats, coreset_k)

        test_normal = rng.normal(0.0, 0.3, size=(10, 16))
        test_anomaly = rng.normal(2.2, 0.3, size=(10, 16))
        norm_scores = np.min(np.linalg.norm(test_normal[:, None, :] - bank[None, :, :], axis=-1), axis=1)
        anom_scores = np.min(np.linalg.norm(test_anomaly[:, None, :] - bank[None, :, :], axis=-1), axis=1)

        # Binary AUROC (anomaly > normal)
        wins = (anom_scores[:, None] > norm_scores[None, :]).sum() + 0.5 * (
            anom_scores[:, None] == norm_scores[None, :]
        ).sum()
        auroc = float(wins) / (len(anom_scores) * len(norm_scores))

    return {
        "mode": "expert",
        "openvocab_best_thresh": round(best_th, 3),
        "openvocab_best_f1": round(best_f1, 4),
        "openvocab_detected": detected,
        "sam_decoder": sam_res,
        "memory_bank_size": int(len(bank)),
        "mean_normal_score": round(float(norm_scores.mean()), 4),
        "mean_anomaly_score": round(float(anom_scores.mean()), 4),
        "patchcore_auroc": round(auroc, 4),
        "latency_ms": round(timer.elapsed_ms, 3),
    }


if __name__ == "__main__":
    print_report("ch04 Expert", run_expert())
