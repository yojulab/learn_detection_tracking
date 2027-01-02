# %% [markdown]
# # 03. Detect vs Track 비교 (Stateless 탐지 vs 영속 ID 추적)
#
# 프레임별 독립 탐지(매 프레임 박스 인덱스 재부여)와
# `MinimalByteTrack` 기반 영속 Track ID 유지를 동일한 프레임 시퀀스에서 나란히 비교합니다.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.draw_utils import (
    draw_detection_boxes,
    draw_tracks_and_trajectories,
    save_comparison_grid,
)
from shared.metrics_core import MinimalByteTrack


# %%
def compare_detect_vs_track() -> Path:
    """stateless 탐지와 persistent ID 트래킹 결과를 2x3 비교 그리드로 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    video_path = dummy_dir / "logistics_mot.mp4"
    frames_det = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    det_by_idx = {int(item["frame_idx"]): item["detections"] for item in frames_det}

    out_dir = OUTPUT_DIR / "ch05"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_grid = out_dir / "03_detect_vs_track.png"

    # high_thresh=0.5(1단계 고신뢰 매칭), low_thresh=0.1(2단계 저신뢰 보존), max_age=10프레임
    tracker = MinimalByteTrack(high_thresh=0.5, low_thresh=0.1, iou_threshold=0.25, max_age=10)
    sample_frames = [5, 22, 35]
    detect_views: list[np.ndarray] = []
    track_views: list[np.ndarray] = []
    detect_titles: list[str] = []
    track_titles: list[str] = []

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
            # 박스 순서가 뒤바뀌면 Stateless Detect는 번호가 바뀌지만 트래커는 IoU로 ID 유지
            ordered_dets = list(reversed(dets)) if f_idx >= 20 else dets
            boxes = np.array([d["bbox"] for d in ordered_dets], dtype=np.float64).reshape(-1, 4)
            scores = np.array([d["score"] for d in ordered_dets], dtype=np.float64)

            tracks = tracker.update(boxes, scores)

            if f_idx in sample_frames:
                stateless_labels = [f"det#{i}" for i in range(len(ordered_dets))]
                det_vis = draw_detection_boxes(
                    frame,
                    boxes.tolist(),
                    labels=stateless_labels,
                    scores=scores.tolist(),
                    class_ids=list(range(len(ordered_dets))),
                )
                trk_vis = draw_tracks_and_trajectories(frame, tracks)
                detect_views.append(det_vis)
                track_views.append(trk_vis)
                detect_titles.append(f"Detect F:{f_idx:02d} (stateless idx)")
                track_titles.append(f"Track F:{f_idx:02d} (persistent ID)")
            f_idx += 1
    finally:
        cap.release()

    images = [*detect_views, *track_views]
    titles = [*detect_titles, *track_titles]
    save_comparison_grid(
        images,
        titles,
        out_grid,
        suptitle="Ch05-03 Stateless Detect vs Persistent Track ID (Order Shuffled at F>=20)",
        cols=3,
    )
    print(f"[ch05/03] 비교 그리드 저장 완료: {out_grid}")
    return out_grid


# %%
if __name__ == "__main__":
    compare_detect_vs_track()
