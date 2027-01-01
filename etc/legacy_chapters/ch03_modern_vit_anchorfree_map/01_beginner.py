"""ch03 Beginner: ViT patch embedding + [CLS] token forward on real scene image & CLIP cosine scoring."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_industrial_parts_scenes


def run_beginner() -> dict:
    seed_everything(42)
    rng = np.random.default_rng(42)
    images, _, _ = load_industrial_parts_scenes()
    # Crop/downsample 64x64 scene to 16x16 for minimal 4x4 patch ViT
    img = images[0][::4, ::4, :]
    p = 4
    patches = img.reshape(4, p, 4, p, 3).transpose(0, 2, 1, 3, 4).reshape(16, p * p * 3)
    proj = rng.normal(0.0, 0.1, size=(p * p * 3, 24))
    tokens = patches @ proj
    cls_tok = rng.normal(0.0, 0.1, size=(1, 24))
    seq = np.vstack([cls_tok, tokens])

    # CLIP-style zero-shot similarity with 3 text embeddings
    text_emb = rng.normal(0.0, 1.0, size=(3, 24))
    img_emb = seq[0] / max(float(np.linalg.norm(seq[0])), 1e-8)
    txt_norm = text_emb / np.maximum(np.linalg.norm(text_emb, axis=1, keepdims=True), 1e-8)
    logits = (txt_norm @ img_emb) * 10.0
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()

    return {
        "mode": "beginner",
        "patch_count": int(len(patches)),
        "sequence_shape": list(seq.shape),
        "zeroshot_pred_idx": int(np.argmax(probs)),
        "zeroshot_prob_sum": round(float(probs.sum()), 6),
    }


if __name__ == "__main__":
    print_report("ch03 Beginner", run_beginner())
