"""ch04 Beginner: Open-vocab region-text dot product & simple anomaly distance score."""

from __future__ import annotations

import numpy as np

from shared.env_config import print_report, seed_everything


def run_beginner() -> dict:
    seed_everything(42)
    rng = np.random.default_rng(42)
    # 4 region embeddings vs 2 text prompts
    regions = rng.normal(0.0, 0.3, size=(4, 16))
    prompts = rng.normal(0.0, 0.3, size=(2, 16))
    regions[1] = prompts[0] + rng.normal(0.0, 0.05, size=16)

    r_u = regions / np.maximum(np.linalg.norm(regions, axis=1, keepdims=True), 1e-8)
    p_u = prompts / np.maximum(np.linalg.norm(prompts, axis=1, keepdims=True), 1e-8)
    scores = r_u @ p_u.T

    # Simple PatchCore-style min-distance anomaly score
    memory_bank = rng.normal(0.0, 0.2, size=(20, 8))
    normal_patch = rng.normal(0.0, 0.2, size=(8,))
    defect_patch = np.full((8,), 1.5)
    score_norm = float(np.min(np.linalg.norm(memory_bank - normal_patch, axis=1)))
    score_def = float(np.min(np.linalg.norm(memory_bank - defect_patch, axis=1)))

    return {
        "mode": "beginner",
        "best_region_for_prompt0": int(np.argmax(scores[:, 0])),
        "normal_anomaly_score": round(score_norm, 4),
        "defect_anomaly_score": round(score_def, 4),
    }


if __name__ == "__main__":
    print_report("ch04 Beginner", run_beginner())
