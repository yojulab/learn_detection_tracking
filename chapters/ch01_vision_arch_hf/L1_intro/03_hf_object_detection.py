# %% [markdown]
# # Ch01.L1-03 Hugging Face 객체탐지 파이프라인
# `shared.model_hub.build_hf_detection_pipeline()`을 활용해
# 초경량 오프라인 YOLOS 기반 객체탐지를 수행하고 결과 이미지를 저장합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, set_seed
from shared.draw_utils import draw_detection_boxes
from shared.model_hub import build_hf_detection_pipeline


# %%
def make_synthetic_scene(size: int = 64) -> np.ndarray:
    """간단한 물류 박스/작업자 도형이 포함된 합성 BGR 이미지를 생성합니다."""
    # OpenCV 캔버스 규격: (H, W, 3) uint8 BGR 채널 순서
    canvas = np.full((size, size, 3), 48, dtype=np.uint8)
    cv2.rectangle(canvas, (8, 12), (28, 48), (60, 200, 90), -1)  # worker 모사
    cv2.rectangle(canvas, (34, 24), (56, 52), (30, 165, 240), -1)  # box 모사
    return canvas


def main() -> None:
    set_seed(42)
    # hub_model=None: 오프라인 초경량 YOLOS 객체탐지 파이프라인 사용
    detector = build_hf_detection_pipeline(hub_model=None, num_labels=3)
    frame_bgr = make_synthetic_scene(size=64)
    # Hugging Face ImageProcessor는 RGB PIL 이미지를 기대하므로 BGR -> RGB 변환
    img_rgb = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    # 미학습 초경량 모델이므로 임계값(threshold=0.01)을 낮춰 출력 스키마를 확인합니다.
    dets = detector(img_rgb, threshold=0.01)
    top_dets = sorted(dets, key=lambda d: float(d["score"]), reverse=True)[:5]
    print(f"[Ch01-03] 총 후보={len(dets)} | 상위 {len(top_dets)}개:")
    boxes, labels, scores = [], [], []
    for d in top_dets:
        # HF object-detection 출력 박스 포맷: {"xmin", "ymin", "xmax", "ymax"} -> xyxy 리스트
        box = d["box"]
        xyxy = [box["xmin"], box["ymin"], box["xmax"], box["ymax"]]
        boxes.append(xyxy)
        labels.append(str(d["label"]))
        scores.append(float(d["score"]))
        print(f"  label={d['label']:<8} score={d['score']:.4f} box={xyxy}")

    # 탐지 결과를 원본 BGR 프레임 위에 그려 output/ch01_hf_detection_preview.png로 저장
    vis = draw_detection_boxes(frame_bgr, boxes, labels=labels, scores=scores)
    out_path = OUTPUT_DIR / "ch01_hf_detection_preview.png"
    cv2.imwrite(str(out_path), vis)
    print(f"[Ch01-03] 시각화 저장 완료: {out_path}")


# %%
if __name__ == "__main__":
    main()
