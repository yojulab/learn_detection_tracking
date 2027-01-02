# %% [markdown]
# # 02. Confidence / IoU 임계값 스윕 분석
#
# `frame_detections.json`의 프레임별 예측 박스(가림 구간의 저신뢰 박스 포함)에 대해
# `conf_thresh`와 `iou_thresh` 조합을 스윕하고, 남은 박스 수와 평균 신뢰도 변화를 시각화합니다.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.metrics_core import nms_numpy


# %%
def _inject_duplicate_jitter(
    dets: list[dict], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """NMS 효과를 관찰하기 위해 각 탐지 박스에 약간의 중복 후보 박스를 생성합니다."""
    boxes: list[list[float]] = []
    scores: list[float] = []
    for d in dets:
        bx1, by1, bx2, by2 = [float(v) for v in d["bbox"]]
        sc = float(d["score"])
        boxes.append([bx1, by1, bx2, by2])
        scores.append(sc)
        # 원본 박스 주변 ±6px 오프셋, 신뢰도 -0.12의 가짜 중복 후보를 주입
        dx, dy = rng.integers(-6, 7, size=2)
        boxes.append([bx1 + dx, by1 + dy, bx2 + dx, by2 + dy])
        scores.append(max(0.05, sc - 0.12))
    return np.asarray(boxes, dtype=np.float64), np.asarray(scores, dtype=np.float64)


# %%
def sweep_thresholds() -> Path:
    """conf/iou 임계값 조합별 평균 탐지 박스 수 히트맵 및 가림 구간 유지율을 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    frames = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    out_dir = OUTPUT_DIR / "ch05"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 2패널 시각화 파일: 좌측(conf×iou 평균 박스 히트맵), 우측(가림 구간 리콜 하락 곡선)
    out_plot = out_dir / "02_conf_iou_sweep.png"

    conf_grid = [0.10, 0.25, 0.45, 0.65, 0.85]
    iou_grid = [0.30, 0.50, 0.70]
    rng = np.random.default_rng(42)

    prepared = [_inject_duplicate_jitter(item["detections"], rng) for item in frames]
    avg_boxes = np.zeros((len(conf_grid), len(iou_grid)), dtype=np.float64)
    occ_boxes = np.zeros(len(conf_grid), dtype=np.float64)

    for ci, conf in enumerate(conf_grid):
        occ_counts: list[int] = []
        for ii, iou in enumerate(iou_grid):
            kept_counts: list[int] = []
            for f_idx, (boxes, scores) in enumerate(prepared):
                # 1차: Confidence 임계값 필터링
                mask = scores >= conf
                if not np.any(mask):
                    kept_counts.append(0)
                    if ii == 1 and 20 <= f_idx <= 25:
                        occ_counts.append(0)
                    continue
                # 2차: IoU 임계값 기반 NMS 중복 제거 (f=20..25는 저신뢰 가림 구간)
                keep = nms_numpy(boxes[mask], scores[mask], iou_threshold=iou)
                kept_counts.append(len(keep))
                if ii == 1 and 20 <= f_idx <= 25:
                    occ_counts.append(len(keep))
            avg_boxes[ci, ii] = float(np.mean(kept_counts))
        occ_boxes[ci] = float(np.mean(occ_counts))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    im = ax1.imshow(avg_boxes, cmap="viridis", aspect="auto")
    ax1.set_xticks(range(len(iou_grid)), [f"{v:.2f}" for v in iou_grid])
    ax1.set_yticks(range(len(conf_grid)), [f"{v:.2f}" for v in conf_grid])
    ax1.set_xlabel("IoU Threshold (NMS)")
    ax1.set_ylabel("Confidence Threshold")
    ax1.set_title("Mean Boxes per Frame")
    for r in range(len(conf_grid)):
        for c in range(len(iou_grid)):
            ax1.text(
                c, r, f"{avg_boxes[r, c]:.2f}", ha="center", va="center", color="white", fontsize=9
            )
    fig.colorbar(im, ax=ax1, shrink=0.85)

    ax2.plot(conf_grid, occ_boxes, marker="o", linewidth=2, color="#e0662b")
    ax2.set_xlabel("Confidence Threshold (IoU=0.50)")
    ax2.set_ylabel("Mean Boxes in Occlusion (f=20..25)")
    ax2.set_title("Occlusion Recall Drop at High Conf")
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Ch05-02 Confidence & IoU Threshold Sweep", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_plot, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"[ch05/02] 스윕 완료 -> {out_plot}")
    for ci, conf in enumerate(conf_grid):
        row = ", ".join(
            f"iou={iou_grid[ii]:.2f}:{avg_boxes[ci, ii]:.2f}" for ii in range(len(iou_grid))
        )
        print(f"  conf={conf:.2f} | {row} | occ_mean={occ_boxes[ci]:.2f}")
    return out_plot


# %%
if __name__ == "__main__":
    sweep_thresholds()
