# %% [markdown]
# # 03. 가상 선분 통과(Line Crossing) In/Out 방향 카운터
#
# 수직 가상 선분 기준 객체 중심점의 부호 변화(이전 프레임 vs 현재 프레임)를 계산하여
# 좌→우(IN) 및 우→좌(OUT) 방향별 통과 카운트를 누적합니다.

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
from shared.draw_utils import draw_line_zone, draw_tracks_and_trajectories, save_comparison_grid
from shared.metrics_core import MinimalByteTrack


# %%
def _signed_side(p1: tuple[int, int], p2: tuple[int, int], pt: tuple[float, float]) -> float:
    """직선(p1->p2) 기준 점 pt의 외적 부호를 반환합니다."""
    # 2D 외적(Cross Product): 양수/음수로 점이 선분의 어느 쪽에 위치하는지 판별
    return (p2[0] - p1[0]) * (pt[1] - p1[1]) - (p2[1] - p1[1]) * (pt[0] - p1[0])


# %%
def run_line_crossing() -> tuple[Path, Path]:
    """가상 카운팅 선분 In/Out 통과 이벤트를 집계하고 스냅샷 그리드를 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    video_path = dummy_dir / "logistics_mot.mp4"
    frames_det = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    det_by_idx = {int(item["frame_idx"]): item["detections"] for item in frames_det}

    out_dir = OUTPUT_DIR / "ch07"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_grid = out_dir / "03_line_crossing_grid.png"
    out_json = out_dir / "03_line_crossing_events.json"

    line_p1 = (160, 40)
    line_p2 = (160, 225)
    tracker = MinimalByteTrack(high_thresh=0.5, low_thresh=0.1, iou_threshold=0.25, max_age=12)
    prev_side: dict[int, float] = {}
    in_count = 0
    out_count = 0
    events: list[dict] = []
    sample_indices = {12, 26, 44}
    grid_images: list[np.ndarray] = []
    grid_titles: list[str] = []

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
                center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                side = _signed_side(line_p1, line_p2, center)
                if tid in prev_side:
                    ps = prev_side[tid]
                    if ps > 0 and side <= 0:
                        in_count += 1
                        events.append({"frame_idx": f_idx, "track_id": tid, "direction": "IN"})
                    elif ps < 0 and side >= 0:
                        out_count += 1
                        events.append({"frame_idx": f_idx, "track_id": tid, "direction": "OUT"})
                prev_side[tid] = side

            if f_idx in sample_indices:
                vis = draw_line_zone(
                    frame, line_p1, line_p2, in_count=in_count, out_count=out_count
                )
                vis = draw_tracks_and_trajectories(vis, tracks)
                grid_images.append(vis)
                grid_titles.append(f"F:{f_idx:02d} IN:{in_count} OUT:{out_count}")
            f_idx += 1
    finally:
        cap.release()

    save_comparison_grid(
        grid_images,
        grid_titles,
        out_grid,
        suptitle=f"Ch07-03 Virtual Line Crossing (IN={in_count}, OUT={out_count})",
        cols=3,
    )
    payload = {"in_count": in_count, "out_count": out_count, "events": events}
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ch07/03] 카운팅 완료: IN={in_count}, OUT={out_count} -> {out_json}")
    return out_json, out_grid


# %%
if __name__ == "__main__":
    run_line_crossing()
