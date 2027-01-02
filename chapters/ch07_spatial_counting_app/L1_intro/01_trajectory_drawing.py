# %% [markdown]
# # 01. Track ID 이동 궤적(Trajectory) 시각화
#
# `collections.deque(maxlen=25)` 버퍼로 객체 ID별 최근 이동 좌표를 유지하고
# `logistics_mot.mp4`의 마지막 프레임 위에 전체 이동 궤적을 렌더링합니다.

# %%
from __future__ import annotations

import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

_start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_ROOT = next((p for p in (_start, *_start.parents) if (p / "shared").is_dir()), _start)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.draw_utils import draw_tracks_and_trajectories
from shared.metrics_core import MinimalByteTrack


# %%
def render_trajectories(max_len: int = 30) -> Path:
    """트랙별 deque 궤적 버퍼를 유지하며 최종 스냅샷 PNG를 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    video_path = dummy_dir / "logistics_mot.mp4"
    frames_det = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    det_by_idx = {int(item["frame_idx"]): item["detections"] for item in frames_det}

    out_dir = OUTPUT_DIR / "ch07"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "01_trajectory_snapshot.png"

    tracker = MinimalByteTrack(high_thresh=0.5, low_thresh=0.1, iou_threshold=0.25, max_age=12)
    # deque(maxlen=max_len): 최근 max_len개 프레임 좌표만 유지해 메모리 무한 증가를 방지
    trajectories: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=max_len))
    last_frame: np.ndarray | None = None
    last_tracks: list[dict] = []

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
                x1, y1, x2, y2 = trk["bbox"]
                # 바닥 접점(Bottom-Center) 기준 궤적 기록
                anchor = (int((x1 + x2) / 2.0), int(y2))
                trajectories[tid].append(anchor)
            last_frame = frame
            last_tracks = tracks
            f_idx += 1
    finally:
        cap.release()

    if last_frame is None:
        raise RuntimeError("프레임을 읽지 못했습니다.")

    traj_lists = {tid: list(pts) for tid, pts in trajectories.items()}
    vis = draw_tracks_and_trajectories(last_frame, last_tracks, traj_lists)
    cv2.putText(
        vis,
        f"Trajectories (maxlen={max_len}, ids={len(traj_lists)})",
        (8, 232),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_png), vis)
    print(f"[ch07/01] 궤적 렌더링 완료 (tracks={len(traj_lists)}) -> {out_png}")
    return out_png


# %%
if __name__ == "__main__":
    render_trajectories()
