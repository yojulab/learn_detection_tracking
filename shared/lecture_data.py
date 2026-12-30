"""Deterministic offline dataset generator and loader helpers for learn_vision_recognition.

Run directly to regenerate all committed assets under ``data/``:
    python -m shared.lecture_data
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = DATA_DIR / "outputs"

BACKBONE_FEATS_PATH = DATA_DIR / "features" / "pretrained_backbone_feats.npz"
DETECTION_SCENES_PATH = DATA_DIR / "detection" / "industrial_parts_scenes.npz"
DETECTION_GT_PATH = DATA_DIR / "detection" / "gt_annotations.json"
WAFER_PATCHES_PATH = DATA_DIR / "anomaly" / "wafer_patches.npz"


def generate_pretrained_backbone_feats(seed: int = 42, out_path: Path = BACKBONE_FEATS_PATH) -> Path:
    """Generate multi-layer pretrained backbone features & imbalanced 3-class labels."""
    rng = np.random.default_rng(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Imbalanced counts: class 0=100, class 1=55, class 2=25 (total 180)
    counts = [100, 55, 25]
    n_classes = len(counts)
    in_dim = 8
    mid_dim = 16
    top_dim = 12

    centers = rng.normal(0.0, 1.8, size=(n_classes, in_dim))
    labels_list: list[np.ndarray] = []
    xs_list: list[np.ndarray] = []
    for cls, cnt in enumerate(counts):
        labels_list.append(np.full(cnt, cls, dtype=np.int64))
        xs_list.append(centers[cls] + rng.normal(0.0, 0.85, size=(cnt, in_dim)))
    x = np.vstack(xs_list).astype(np.float32)
    y = np.concatenate(labels_list)
    perm = rng.permutation(len(y))
    x, y = x[perm], y[perm]

    w_mid = rng.normal(0.0, 0.45, size=(in_dim, mid_dim)).astype(np.float32)
    w_top = rng.normal(0.0, 0.45, size=(mid_dim, top_dim)).astype(np.float32)
    feat_mid = np.maximum(0.0, x @ w_mid).astype(np.float32)
    feat_top = np.maximum(0.0, feat_mid @ w_top).astype(np.float32)

    np.savez_compressed(
        out_path,
        raw_inputs=x,
        layer_mid=feat_mid,
        layer_top=feat_top,
        init_w_mid=w_mid,
        init_w_top=w_top,
        labels=y,
        class_names=np.array(["normal_part", "surface_scratch", "missing_pin"]),
    )
    return out_path


def generate_industrial_parts_scenes(
    seed: int = 42,
    scenes_path: Path = DETECTION_SCENES_PATH,
    gt_path: Path = DETECTION_GT_PATH,
) -> tuple[Path, Path]:
    """Generate 8 deterministic 64x64 RGB industrial-part scenes with GT boxes & pixel masks."""
    rng = np.random.default_rng(seed)
    scenes_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.parent.mkdir(parents=True, exist_ok=True)

    num_scenes = 8
    size = 64
    images = np.zeros((num_scenes, size, size, 3), dtype=np.float32)
    masks = np.zeros((num_scenes, size, size), dtype=np.uint8)
    annotations: list[dict[str, Any]] = []

    palette = [
        np.array([0.85, 0.35, 0.25], dtype=np.float32),  # bracket
        np.array([0.25, 0.78, 0.55], dtype=np.float32),  # bolt
        np.array([0.30, 0.55, 0.90], dtype=np.float32),  # connector
    ]
    class_names = ["bracket", "bolt", "connector"]

    for s_idx in range(num_scenes):
        bg = 0.12 + rng.normal(0.0, 0.03, size=(size, size, 3)).astype(np.float32)
        bg = np.clip(bg, 0.0, 1.0)
        mask = np.zeros((size, size), dtype=np.uint8)
        boxes: list[dict[str, Any]] = []

        # Place 2-3 well-separated synthetic parts per scene
        slots = [
            (6, 6, 24, 24),
            (32, 8, 54, 28),
            (14, 36, 40, 56),
        ]
        n_objs = 2 if s_idx % 2 == 0 else 3
        for o_idx in range(n_objs):
            x1, y1, x2, y2 = slots[o_idx]
            dx = int(rng.integers(-2, 3))
            dy = int(rng.integers(-2, 3))
            x1 = max(2, min(size - 16, x1 + dx))
            y1 = max(2, min(size - 16, y1 + dy))
            x2 = max(x1 + 10, min(size - 2, x2 + dx))
            y2 = max(y1 + 10, min(size - 2, y2 + dy))
            cls = (s_idx + o_idx) % 3
            bg[y1:y2, x1:x2] = np.clip(
                palette[cls] + rng.normal(0.0, 0.04, size=(y2 - y1, x2 - x1, 3)),
                0.0,
                1.0,
            )
            mask[y1:y2, x1:x2] = 1
            boxes.append({
                "class_id": cls,
                "class_name": class_names[cls],
                "bbox_xyxy": [x1, y1, x2, y2],
            })

        images[s_idx] = bg
        masks[s_idx] = mask
        annotations.append({"scene_id": s_idx, "size": size, "objects": boxes})

    np.savez_compressed(scenes_path, images=images, masks=masks)
    gt_path.write_text(
        json.dumps({"num_scenes": num_scenes, "image_size": size, "scenes": annotations}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return scenes_path, gt_path


def generate_wafer_patches(seed: int = 42, out_path: Path = WAFER_PATCHES_PATH) -> Path:
    """Generate normal memory-bank patches and normal/defect test patches for PatchCore."""
    rng = np.random.default_rng(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dim = 16
    # Normal wafer patches clustered near 2 nominal operating modes
    bank_a = rng.normal(-0.2, 0.25, size=(50, dim))
    bank_b = rng.normal(0.2, 0.25, size=(50, dim))
    normal_bank = np.vstack([bank_a, bank_b]).astype(np.float32)

    test_normal = np.vstack([
        rng.normal(-0.2, 0.25, size=(12, dim)),
        rng.normal(0.2, 0.25, size=(12, dim)),
    ]).astype(np.float32)
    test_defect = np.vstack([
        rng.normal(1.8, 0.35, size=(12, dim)),
        rng.normal(-1.9, 0.35, size=(12, dim)),
    ]).astype(np.float32)

    np.savez_compressed(
        out_path,
        normal_bank=normal_bank,
        test_normal=test_normal,
        test_defect=test_defect,
    )
    return out_path


def generate_all(seed: int = 42) -> dict[str, str]:
    """Generate all deterministic data files for learn_vision_recognition."""
    p_feat = generate_pretrained_backbone_feats(seed=seed)
    p_scn, p_gt = generate_industrial_parts_scenes(seed=seed)
    p_waf = generate_wafer_patches(seed=seed)
    return {
        "pretrained_backbone_feats": str(p_feat.relative_to(REPO_ROOT)),
        "industrial_parts_scenes": str(p_scn.relative_to(REPO_ROOT)),
        "gt_annotations": str(p_gt.relative_to(REPO_ROOT)),
        "wafer_patches": str(p_waf.relative_to(REPO_ROOT)),
    }


def load_pretrained_backbone_feats() -> dict[str, np.ndarray]:
    if not BACKBONE_FEATS_PATH.exists():
        generate_pretrained_backbone_feats()
    with np.load(BACKBONE_FEATS_PATH) as data:
        return {k: data[k] for k in data.files}


def load_industrial_parts_scenes() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not DETECTION_SCENES_PATH.exists() or not DETECTION_GT_PATH.exists():
        generate_industrial_parts_scenes()
    with np.load(DETECTION_SCENES_PATH) as data:
        images = data["images"].astype(np.float32)
        masks = data["masks"].astype(np.uint8)
    gt = json.loads(DETECTION_GT_PATH.read_text(encoding="utf-8"))
    return images, masks, gt


def load_wafer_patches() -> dict[str, np.ndarray]:
    if not WAFER_PATCHES_PATH.exists():
        generate_wafer_patches()
    with np.load(WAFER_PATCHES_PATH) as data:
        return {k: data[k].astype(np.float32) for k in data.files}


def get_outputs_dir(subdir: str = "") -> Path:
    path = OUTPUTS_DIR / subdir if subdir else OUTPUTS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    summary = generate_all(seed=42)
    print(json.dumps({"generated": summary}, ensure_ascii=False, indent=2))
