"""ch04 Beginner: Open-vocab region-text dot product & wafer anomaly score on real NPZ."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_wafer_patches


def run_beginner() -> dict:
    seed_everything(42)
    rng = np.random.default_rng(42)
    wafer = load_wafer_patches()

    regions = rng.normal(0.0, 0.3, size=(4, 16))
    prompts = rng.normal(0.0, 0.3, size=(2, 16))
    regions[1] = prompts[0] + rng.normal(0.0, 0.05, size=16)

    r_u = regions / np.maximum(np.linalg.norm(regions, axis=1, keepdims=True), 1e-8)
    p_u = prompts / np.maximum(np.linalg.norm(prompts, axis=1, keepdims=True), 1e-8)
    scores = r_u @ p_u.T

    memory_bank = wafer["normal_bank"]
    normal_patch = wafer["test_normal"][0]
    defect_patch = wafer["test_defect"][0]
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
