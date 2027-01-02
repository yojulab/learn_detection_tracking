# %% [markdown]
# # 02. 다각형 ROI 침입 감지 (`cv2.pointPolygonTest`)
#
# 위험 작업 구역을 다각형 ROI로 정의하고 추적 객체의 하단 중심점(Bottom-Center)이
# 구역 내부 또는 경계에 있는지 `cv2.pointPolygonTest`로 판별합니다.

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
from shared.draw_utils import draw_polygon_zone, draw_tracks_and_trajectories, save_comparison_grid
from shared.metrics_core import MinimalByteTrack


# %%
def run_polygon_intrusion() -> tuple[Path, Path]:
    """ROI 다각형 침입 이벤트를 감지하고 로그 JSON 및 그리드 PNG를 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    video_path = dummy_dir / "logistics_mot.mp4"
    frames_det = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    det_by_idx = {int(item["frame_idx"]): item["detections"] for item in frames_det}

    out_dir = OUTPUT_DIR / "ch07"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_grid = out_dir / "02_roi_intrusion_grid.png"
    out_json = out_dir / "02_roi_intrusion_events.json"

    # 위험 구역(ROI) 다각형 꼭짓점 좌표 (시계 방향 픽셀 좌표, int32 배열)
    polygon = [(110, 75), (235, 75), (235, 195), (110, 195)]
    poly_np = np.array(polygon, dtype=np.int32)

    tracker = MinimalByteTrack(high_thresh=0.5, low_thresh=0.1, iou_threshold=0.25, max_age=12)
    inside_prev: set[int] = set()
    events: list[dict] = []
    sample_indices = {6, 18, 30}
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

            inside_now: set[int] = set()
            for trk in tracks:
                tid = int(trk["track_id"])
                x1, y1, x2, y2 = trk["bbox"]
                anchor = (float((x1 + x2) / 2.0), float(y2))
                # measureDist=False: +1(내부), 0(경계), -1(외부) 반환 -> >=0이면 구역 안
                dist = cv2.pointPolygonTest(poly_np, anchor, False)
                if dist >= 0:
                    inside_now.add(tid)
                    # 직전 프레임에 없었는데 현재 들어왔으면 ENTER 이벤트 1회 기록
                    if tid not in inside_prev:
                        events.append(
                            {
                                "frame_idx": f_idx,
                                "track_id": tid,
                                "event": "ENTER",
                                "anchor": anchor,
                            }
                        )
            # 직전 프레임에 있었는데 현재 나간 ID는 EXIT 이벤트로 기록
            for tid in inside_prev - inside_now:
                events.append({"frame_idx": f_idx, "track_id": tid, "event": "EXIT"})
            inside_prev = inside_now

            if f_idx in sample_indices:
                zone_color = (0, 0, 255) if inside_now else (0, 180, 90)
                label = f"ALERT({len(inside_now)})" if inside_now else "SAFE"
                vis = draw_polygon_zone(frame, polygon, color=zone_color, alpha=0.22, label=label)
                vis = draw_tracks_and_trajectories(vis, tracks)
                grid_images.append(vis)
                grid_titles.append(f"F:{f_idx:02d} {label}")
            f_idx += 1
    finally:
        cap.release()

    save_comparison_grid(
        grid_images, grid_titles, out_grid, suptitle="Ch07-02 Polygon ROI Intrusion", cols=3
    )
    out_json.write_text(json.dumps(events, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ch07/02] 침입 이벤트 {len(events)}건 기록 -> {out_json}, {out_grid}")
    return out_json, out_grid


# %%
if __name__ == "__main__":
    run_polygon_intrusion()
