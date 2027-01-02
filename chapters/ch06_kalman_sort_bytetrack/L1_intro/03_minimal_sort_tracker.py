# %% [markdown]
# # 03. 최소 기능 SORT 트래커 실행
#
# `MinimalSORT` (Kalman Filter + Hungarian Matching)를 `frame_detections.json` 및
# `logistics_mot.mp4`에 적용하고 추적 ID 및 이동 궤적 그리드를 저장합니다.

# %%
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.draw_utils import draw_tracks_and_trajectories, save_comparison_grid
from shared.metrics_core import MinimalSORT


# %%
def run_minimal_sort() -> Path:
    """MinimalSORT로 전체 영상을 추적하고 핵심 프레임 그리드를 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    video_path = dummy_dir / "logistics_mot.mp4"
    frames_det = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    det_by_idx = {int(item["frame_idx"]): item["detections"] for item in frames_det}

    out_dir = OUTPUT_DIR / "ch06"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_grid = out_dir / "03_minimal_sort_grid.png"

    # SORT 핵심 파라미터: iou_threshold(매칭 최소 겹침), max_age(유지 수명), min_score(신뢰도 컷)
    tracker = MinimalSORT(iou_threshold=0.25, max_age=5, min_score=0.45)
    trajectories: dict[int, list[tuple[int, int]]] = defaultdict(list)
    sample_indices = {0, 12, 22, 28, 36, 46}
    grid_images: list[np.ndarray] = []
    grid_titles: list[str] = []
    seen_ids: set[int] = set()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"비디오 열기 실패: {video_path}")

    f_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = det_by_idx.get(f_idx, [])
            boxes = np.array([d["bbox"] for d in dets], dtype=np.float64).reshape(-1, 4)
            scores = np.array([d["score"] for d in dets], dtype=np.float64)
            tracks = tracker.update(boxes, scores)
            for trk in tracks:
                tid = int(trk["track_id"])
                seen_ids.add(tid)
                # 박스 중심점(cx, cy)을 ID별 이동 궤적에 누적
                x1, y1, x2, y2 = trk["bbox"]
                trajectories[tid].append((int((x1 + x2) / 2.0), int((y1 + y2) / 2.0)))

            if f_idx in sample_indices:
                vis = draw_tracks_and_trajectories(frame, tracks, trajectories)
                grid_images.append(vis)
                grid_titles.append(f"SORT F:{f_idx:02d} (active={len(tracks)})")
            f_idx += 1
    finally:
        cap.release()

    save_comparison_grid(
        grid_images,
        grid_titles,
        out_grid,
        suptitle=f"Ch06-03 MinimalSORT Tracking (Total Unique IDs={len(seen_ids)})",
        cols=3,
    )
    print(
        f"[ch06/03] MinimalSORT 완료 | 고유 ID 수={len(seen_ids)} | "
        f"IDs={sorted(seen_ids)} | {out_grid}"
    )
    return out_grid


# %%
if __name__ == "__main__":
    run_minimal_sort()
