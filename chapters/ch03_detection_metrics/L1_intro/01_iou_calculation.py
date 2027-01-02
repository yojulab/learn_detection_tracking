# %% [markdown]
# # Ch03.L1-01 IoU(Intersection over Union) 계산
# 두 바운딩박스의 겹침 정도를 계산하는 IoU 수식과 벡터화된 IoU 행렬 계산을 확인합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.metrics_core import compute_iou_matrix, compute_iou_xyxy


# %%
def main() -> None:
    # 모든 박스는 픽셀 좌표계 [x1, y1, x2, y2](xyxy) 형식
    pairs = [
        ("완전 일치", [0, 0, 10, 10], [0, 0, 10, 10]),  # IoU = 1.0
        ("절반 중첩", [0, 0, 10, 10], [5, 0, 15, 10]),  # 교집합 50 / 합집합 150 = 0.3333
        ("완전 분리", [0, 0, 10, 10], [20, 20, 30, 30]),  # IoU = 0.0
        ("내부 포함", [0, 0, 20, 20], [5, 5, 15, 15]),  # 교집합 100 / 합집합 400 = 0.25
    ]
    print("[Ch03-01] 쌍별 IoU 계산:")
    for label, box_a, box_b in pairs:
        iou = compute_iou_xyxy(box_a, box_b)
        print(f"  {label:<10} A={box_a} B={box_b} -> IoU={iou:.4f}")

    # (N=2, 4) vs (M=3, 4) 박스 배열을 브로드캐스팅해 (2, 3) IoU 행렬을 한 번에 계산
    boxes_a = np.array([[0, 0, 10, 10], [20, 20, 40, 40]])
    boxes_b = np.array([[5, 0, 15, 10], [22, 22, 38, 38], [60, 60, 80, 80]])
    mat = compute_iou_matrix(boxes_a, boxes_b)
    print("\n[Ch03-01] 벡터화 IoU 행렬 shape=", mat.shape)
    print(np.round(mat, 4))


# %%
if __name__ == "__main__":
    main()
