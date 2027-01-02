"""L3 심화: ThreadPoolExecutor 기반 다중 카메라 스트림 병렬 모니터링.

`logistics_mot.mp4`(CAM1)와 `logistics_cam2.mp4`(CAM2)를 병렬 워커 스레드에서 동시 분석하여
각 카메라별 추적/구역 침입/선분 통과 이벤트를 단일 JSON 로그로 병합 저장합니다.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.metrics_core import MinimalByteTrack


def _process_camera_stream(
    camera_id: str,
    video_path: Path,
    det_by_idx: dict[int, list[dict]],
    polygon: np.ndarray,
    line_x: int = 160,
) -> dict[str, Any]:
    """단일 카메라 스트림을 추적하고 침입/선분 통과 이벤트를 반환합니다."""
    t0 = time.perf_counter()
    tracker = MinimalByteTrack(high_thresh=0.5, low_thresh=0.1, iou_threshold=0.25, max_age=12)
    prev_cx: dict[int, float] = {}
    inside_prev: set[int] = set()
    in_count = 0
    out_count = 0
    events: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"[{camera_id}] 비디오 열기 실패: {video_path}")

    f_idx = 0
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            dets = det_by_idx.get(f_idx, [])
            boxes = np.array([d["bbox"] for d in dets], dtype=np.float64).reshape(-1, 4)
            scores = np.array([d["score"] for d in dets], dtype=np.float64)
            tracks = tracker.update(boxes, scores)

            inside_now: set[int] = set()
            for trk in tracks:
                tid = int(trk["track_id"])
                seen_ids.add(tid)
                x1, y1, x2, y2 = trk["bbox"]
                cx = float((x1 + x2) / 2.0)
                if cv2.pointPolygonTest(polygon, (cx, float(y2)), False) >= 0:
                    inside_now.add(tid)
                    if tid not in inside_prev:
                        events.append(
                            {
                                "camera_id": camera_id,
                                "frame_idx": f_idx,
                                "track_id": tid,
                                "event": "ZONE_ENTER",
                            }
                        )
                if tid in prev_cx:
                    if prev_cx[tid] < line_x <= cx:
                        in_count += 1
                        events.append(
                            {
                                "camera_id": camera_id,
                                "frame_idx": f_idx,
                                "track_id": tid,
                                "event": "LINE_IN",
                            }
                        )
                    elif prev_cx[tid] > line_x >= cx:
                        out_count += 1
                        events.append(
                            {
                                "camera_id": camera_id,
                                "frame_idx": f_idx,
                                "track_id": tid,
                                "event": "LINE_OUT",
                            }
                        )
                prev_cx[tid] = cx
            inside_prev = inside_now
            f_idx += 1
    finally:
        cap.release()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "camera_id": camera_id,
        "video": video_path.name,
        "frames_processed": f_idx,
        "unique_tracks": len(seen_ids),
        "line_in": in_count,
        "line_out": out_count,
        "elapsed_ms": round(elapsed_ms, 2),
        "events": events,
    }


def run_multi_stream() -> Path:
    """두 카메라 스트림을 ThreadPoolExecutor로 병렬 처리하고 통합 JSON 로그를 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    frames_det = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    det_by_idx = {int(item["frame_idx"]): item["detections"] for item in frames_det}
    polygon = np.array([[105, 75], [225, 75], [225, 195], [105, 195]], dtype=np.int32)

    streams = [
        ("CAM1", dummy_dir / "logistics_mot.mp4"),
        ("CAM2", dummy_dir / "logistics_cam2.mp4"),
    ]

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    # 카메라별 독립 트래커 상태를 가지므로 max_workers=2 스레드 풀로 안전하게 병렬 실행
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            pool.submit(_process_camera_stream, cam_id, vpath, det_by_idx, polygon): cam_id
            for cam_id, vpath in streams
        }
        for fut in as_completed(futures):
            results.append(fut.result())
    results.sort(key=lambda r: r["camera_id"])
    wall_ms = (time.perf_counter() - t_start) * 1000.0

    # 모든 카메라의 이벤트를 프레임 -> 카메라 -> 트랙 ID 순으로 정렬해 통합 로그 생성
    unified_events = [ev for r in results for ev in r["events"]]
    unified_events.sort(key=lambda e: (e["frame_idx"], e["camera_id"], e["track_id"]))

    out_dir = OUTPUT_DIR / "ch07"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "multi_stream_events.json"

    payload = {
        "streams_count": len(results),
        "wall_time_ms": round(wall_ms, 2),
        "total_events": len(unified_events),
        "cameras": [{k: v for k, v in r.items() if k != "events"} for r in results],
        "events": unified_events,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[ch07/L3] 다중 스트림 완료 | streams={len(results)} | wall={wall_ms:.1f}ms "
        f"| total_events={len(unified_events)} -> {out_json}"
    )
    return out_json


if __name__ == "__main__":
    run_multi_stream()
