"""L2 실습: Supervision 라이브러리(PolygonZone / LineZone) 기반 구역 모니터링.

실제 `supervision`의 `Detections`, `PolygonZone`, `LineZone` API를 사용하여
`logistics_mot.mp4` + `frame_detections.json`을 분석하고 JSON 이벤트 로그 및 스냅샷 PNG를 저장합니다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.draw_utils import draw_line_zone, draw_polygon_zone, draw_tracks_and_trajectories
from shared.metrics_core import MinimalByteTrack


def run_supervision_monitor() -> tuple[Path, Path]:
    """supervision PolygonZone/LineZone API로 구역 모니터링을 수행합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    video_path = dummy_dir / "logistics_mot.mp4"
    frames_det = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    det_by_idx = {int(item["frame_idx"]): item["detections"] for item in frames_det}

    out_dir = OUTPUT_DIR / "ch07"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "supervision_zone_events.json"
    out_png = out_dir / "supervision_zone_snapshot.png"

    polygon = np.array([[100, 75], [220, 75], [220, 200], [100, 200]], dtype=np.int32)
    poly_zone = sv.PolygonZone(polygon=polygon)
    line_start = sv.Point(x=160, y=35)
    line_end = sv.Point(x=160, y=225)
    line_zone = sv.LineZone(start=line_start, end=line_end)

    tracker = MinimalByteTrack(high_thresh=0.5, low_thresh=0.1, iou_threshold=0.25, max_age=12)
    events: list[dict] = []
    snapshot: np.ndarray | None = None
    max_occupancy = 0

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

            if tracks:
                # supervision.Detections 표준 dtype:
                # xyxy/confidence=float32, class_id/tracker_id=int32
                xyxy = np.array([t["bbox"] for t in tracks], dtype=np.float32)
                conf = np.array([t["score"] for t in tracks], dtype=np.float32)
                cls_id = np.zeros(len(tracks), dtype=np.int32)
                trk_id = np.array([t["track_id"] for t in tracks], dtype=np.int32)
                sv_dets = sv.Detections(
                    xyxy=xyxy, confidence=conf, class_id=cls_id, tracker_id=trk_id
                )

                # PolygonZone은 구역 내 체류 여부 불리언 배열, LineZone은 IN/OUT 교차 배열을 반환
                in_poly = poly_zone.trigger(detections=sv_dets)
                crossed_in, crossed_out = line_zone.trigger(detections=sv_dets)
                occ = int(np.sum(in_poly))
                max_occupancy = max(max_occupancy, occ)
                if occ > 0:
                    zone_ids = [int(trk_id[i]) for i, flag in enumerate(in_poly) if flag]
                    events.append(
                        {
                            "frame_idx": f_idx,
                            "type": "ZONE_OCCUPANCY",
                            "count": occ,
                            "track_ids": zone_ids,
                        }
                    )
                for i, flag in enumerate(crossed_in):
                    if flag:
                        events.append(
                            {"frame_idx": f_idx, "type": "LINE_IN", "track_id": int(trk_id[i])}
                        )
                for i, flag in enumerate(crossed_out):
                    if flag:
                        events.append(
                            {"frame_idx": f_idx, "type": "LINE_OUT", "track_id": int(trk_id[i])}
                        )

            if f_idx == 28:
                vis = draw_polygon_zone(
                    frame,
                    [tuple(pt) for pt in polygon.tolist()],
                    color=(0, 0, 255),
                    alpha=0.18,
                    label=f"SV ZONE ({poly_zone.current_count})",
                )
                vis = draw_line_zone(
                    vis,
                    (line_start.x, line_start.y),
                    (line_end.x, line_end.y),
                    in_count=int(line_zone.in_count),
                    out_count=int(line_zone.out_count),
                )
                snapshot = draw_tracks_and_trajectories(vis, tracks)
            f_idx += 1
    finally:
        cap.release()

    if snapshot is not None:
        cv2.imwrite(str(out_png), snapshot)

    report = {
        "supervision_version": getattr(sv, "__version__", "unknown"),
        "frames_processed": f_idx,
        "max_zone_occupancy": max_occupancy,
        "line_in_count": int(line_zone.in_count),
        "line_out_count": int(line_zone.out_count),
        "event_count": len(events),
        "events": events,
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[ch07/L2] Supervision 모니터 완료 | max_occ={max_occupancy} | "
        f"IN={line_zone.in_count}, OUT={line_zone.out_count} | events={len(events)}"
    )
    return out_json, out_png


if __name__ == "__main__":
    run_supervision_monitor()
