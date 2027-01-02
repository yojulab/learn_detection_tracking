# %% [markdown]
# # 02. 헝가리안 알고리즘(Hungarian Matching) 데이터 연관
#
# 이전 프레임 트랙 예측 박스와 현재 프레임 탐지 박스 간의 IoU 행렬에서
# 비용 행렬(`1 - IoU`)을 구성하고 `scipy.optimize.linear_sum_assignment`로 최적 1:1 매칭을 구합니다.

# %%
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.metrics_core import compute_iou_matrix


# %%
def run_hungarian_demo(iou_threshold: float = 0.25) -> Path:
    """IoU 비용 행렬에 헝가리안 매칭을 적용하고 매칭 결과를 히트맵으로 저장합니다."""
    set_seed(42)
    ensure_dummy_data()
    out_dir = OUTPUT_DIR / "ch06"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_plot = out_dir / "02_hungarian_matching.png"

    track_boxes = np.array(
        [
            [20, 90, 56, 138],
            [240, 105, 280, 143],
            [62, 170, 96, 204],
        ],
        dtype=np.float64,
    )
    det_boxes = np.array(
        [
            [246, 106, 286, 144],  # T1 매칭
            [25, 91, 61, 139],    # T0 매칭
            [180, 30, 210, 62],   # 신규 탐지 (미매칭)
            [65, 168, 99, 202],   # T2 매칭
        ],
        dtype=np.float64,
    )

    # IoU가 클수록 좋은 매칭이므로 비용 행렬은 cost = 1 - IoU (작을수록 우수)
    iou_mat = compute_iou_matrix(track_boxes, det_boxes)
    cost_mat = 1.0 - iou_mat
    # 헝가리안 알고리즘으로 전체 비용 합이 최소가 되는 1:1 할당 인덱스 쌍 탐색
    row_ind, col_ind = linear_sum_assignment(cost_mat)

    matches: list[tuple[int, int, float]] = []
    unmatched_tracks = set(range(len(track_boxes)))
    unmatched_dets = set(range(len(det_boxes)))
    for r, c in zip(row_ind, col_ind):
        iou_val = float(iou_mat[r, c])
        # 최소 겹침 임계값(iou_threshold) 이상인 쌍만 유효 매칭으로 채택
        if iou_val >= iou_threshold:
            matches.append((int(r), int(c), iou_val))
            unmatched_tracks.discard(int(r))
            unmatched_dets.discard(int(c))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    im = ax1.imshow(iou_mat, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(len(det_boxes)), [f"D{i}" for i in range(len(det_boxes))])
    ax1.set_yticks(range(len(track_boxes)), [f"T{i}" for i in range(len(track_boxes))])
    ax1.set_title("IoU Matrix (with Matched Pairs)")
    matched_set = {(r, c) for r, c, _ in matches}
    for r in range(len(track_boxes)):
        for c in range(len(det_boxes)):
            tag = f"{iou_mat[r, c]:.2f}" + (" *" if (r, c) in matched_set else "")
            color = "white" if iou_mat[r, c] > 0.5 else "black"
            ax1.text(
                c, r, tag, ha="center", va="center", color=color, fontsize=9, fontweight="bold"
            )
    fig.colorbar(im, ax=ax1, shrink=0.85)

    im2 = ax2.imshow(cost_mat, cmap="OrRd", vmin=0.0, vmax=1.0)
    ax2.set_xticks(range(len(det_boxes)), [f"D{i}" for i in range(len(det_boxes))])
    ax2.set_yticks(range(len(track_boxes)), [f"T{i}" for i in range(len(track_boxes))])
    ax2.set_title("Cost Matrix (1 - IoU)")
    for r in range(len(track_boxes)):
        for c in range(len(det_boxes)):
            ax2.text(
                c, r, f"{cost_mat[r, c]:.2f}", ha="center", va="center", color="black", fontsize=9
            )
    fig.colorbar(im2, ax=ax2, shrink=0.85)

    fig.suptitle(
        "Ch06-02 Hungarian Matching via linear_sum_assignment", fontsize=12, fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(out_plot, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"[ch06/02] 매칭 결과 (IoU>={iou_threshold}): {matches}")
    print(f"[ch06/02] 미매칭 트랙={sorted(unmatched_tracks)}, 미매칭 탐지={sorted(unmatched_dets)}")
    print(f"[ch06/02] 저장 완료: {out_plot}")
    return out_plot


# %%
if __name__ == "__main__":
    run_hungarian_demo()
