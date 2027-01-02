# %% [markdown]
# # Ch03.L1-02 NMS(Non-Maximum Suppression) 알고리즘
# 중복 예측 바운딩박스를 신뢰도 정렬과 IoU 임계값 기준으로 제거하는 NMS 과정을 실습합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR
from shared.draw_utils import draw_detection_boxes, save_comparison_grid
from shared.metrics_core import nms_numpy


# %%
def main() -> None:
    # 동일 객체 주변의 중복 예측 박스 5개 (좌측 그룹 3개, 우측 그룹 2개), 형식: xyxy
    boxes = np.array(
        [
            [20, 20, 90, 90],
            [26, 24, 94, 94],
            [18, 22, 86, 88],
            [130, 40, 200, 120],
            [135, 44, 205, 122],
        ],
        dtype=np.float64,
    )
    scores = np.array([0.92, 0.78, 0.65, 0.88, 0.54], dtype=np.float64)

    # 신뢰도 최고 박스 기준으로 IoU > 0.5인 중복 박스를 억제 -> 그룹당 1개(총 2개)만 유지
    keep = nms_numpy(boxes, scores, iou_threshold=0.5)
    print(f"[Ch03-02] 입력 박스 수={len(boxes)} -> NMS 후 유지 인덱스={keep}")
    for idx in keep:
        print(f"  keep idx={idx} score={scores[idx]:.2f} box={boxes[idx].tolist()}")

    # OpenCV BGR 배경 캔버스 (H=160, W=240, C=3) 위에 NMS 전/후 비교 이미지 생성
    base = np.full((160, 240, 3), 38, dtype=np.uint8)
    before = draw_detection_boxes(
        base, boxes, labels=[f"b{i}" for i in range(len(boxes))], scores=scores
    )
    after = draw_detection_boxes(
        base,
        boxes[keep],
        labels=[f"b{i}" for i in keep],
        scores=scores[keep],
    )
    out_path = OUTPUT_DIR / "ch03_nms_before_after.png"
    save_comparison_grid(
        [before, after], ["Before NMS (5 boxes)", "After NMS (2 boxes)"], out_path
    )
    print(f"[Ch03-02] 비교 이미지 저장 완료: {out_path}")


# %%
if __name__ == "__main__":
    main()
