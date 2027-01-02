"""L3 심화: BoT-SORT YAML 설정 생성, GMC/Re-ID 개념 시연 및 MOT 포맷 로그 출력.

Ultralytics 호환 BoT-SORT 설정 YAML을 생성·검증하고, `logistics_mot.mp4`에 대해
경량 GMC(프레임 위상 상관 이동 보정)와 HSV 히스토그램 기반 Re-ID 코사인 유사도 재식별을
결합한 추적을 수행하여 MOTChallenge 포맷 TXT 로그를 저장합니다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import OUTPUT_DIR, ensure_dummy_data, set_seed
from shared.metrics_core import MinimalByteTrack


def _write_botsort_yaml(path: Path) -> dict:
    """BoT-SORT 커스텀 설정 YAML을 생성하고 파싱된 딕셔너리를 반환합니다."""
    # Ultralytics BoT-SORT 주요 파라미터: GMC(카메라 움직임 보정) + Re-ID(외관 임베딩 재식별)
    cfg = {
        "tracker_type": "botsort",
        "track_high_thresh": 0.5,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.6,
        "track_buffer": 30,
        "match_thresh": 0.8,
        "fuse_score": True,
        "gmc_method": "sparseOptFlow",
        "proximity_thresh": 0.5,
        "appearance_thresh": 0.25,
        "with_reid": True,
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _estimate_gmc_shift(prev_gray: np.ndarray, curr_gray: np.ndarray) -> tuple[float, float]:
    """두 연속 그레이 프레임 간 카메라 전역 이동량(dx, dy)을 위상 상관으로 추정합니다."""
    # cv2.phaseCorrelate 입력은 float32 2D 그레이스케일 배열 필요
    (dx, dy), _ = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(curr_gray))
    return float(dx), float(dy)


def _extract_hsv_embedding(frame_bgr: np.ndarray, bbox: list[float]) -> np.ndarray:
    """바운딩박스 크롭 영역의 정규화된 HSV 색상 히스토그램을 Re-ID 임베딩으로 추출합니다."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    # 이미지 경계 밖 좌표로 인한 빈 슬라이스 방지를 위해 클리핑
    x1, x2 = max(0, min(w - 1, x1)), max(1, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(1, min(h, y2))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros(16, dtype=np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 색상(Hue, 범위 [0, 180)) 16-bin 히스토그램을 L2 정규화해 코사인 유사도 비교에 사용
    hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    return hist / norm if norm > 1e-6 else hist


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-6 else 0.0


def run_botsort_reid() -> tuple[Path, Path]:
    """BoT-SORT 설정 + GMC + Re-ID 시연을 실행하고 MOT 포맷 로그 TXT를 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    video_path = dummy_dir / "logistics_mot.mp4"
    frames_det = json.loads((dummy_dir / "frame_detections.json").read_text(encoding="utf-8"))
    det_by_idx = {int(item["frame_idx"]): item["detections"] for item in frames_det}

    out_dir = OUTPUT_DIR / "ch06"
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = out_dir / "botsort_custom.yaml"
    mot_log_path = out_dir / "botsort_mot_log.txt"

    cfg = _write_botsort_yaml(yaml_path)
    tracker = MinimalByteTrack(
        high_thresh=float(cfg["track_high_thresh"]),
        low_thresh=float(cfg["track_low_thresh"]),
        iou_threshold=0.25,
        max_age=int(cfg["track_buffer"]),
    )

    reid_gallery: dict[int, np.ndarray] = {}
    mot_lines: list[str] = []
    gmc_shifts: list[tuple[float, float]] = []
    reid_matches = 0
    prev_gray: np.ndarray | None = None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"비디오 열기 실패: {video_path}")

    f_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                gmc_shifts.append(_estimate_gmc_shift(prev_gray, gray))
            prev_gray = gray

            dets = det_by_idx.get(f_idx, [])
            boxes = np.array([d["bbox"] for d in dets], dtype=np.float64).reshape(-1, 4)
            scores = np.array([d["score"] for d in dets], dtype=np.float64)
            tracks = tracker.update(boxes, scores)

            for trk in tracks:
                tid = int(trk["track_id"])
                bbox = [float(v) for v in trk["bbox"]]
                score = float(trk["score"])
                emb = _extract_hsv_embedding(frame, bbox)
                if tid in reid_gallery:
                    sim = _cosine_similarity(reid_gallery[tid], emb)
                    if sim >= 0.7:
                        reid_matches += 1
                    reid_gallery[tid] = 0.8 * reid_gallery[tid] + 0.2 * emb
                else:
                    reid_gallery[tid] = emb

                x1, y1, x2, y2 = bbox
                w_box, h_box = max(0.0, x2 - x1), max(0.0, y2 - y1)
                # MOTChallenge format: frame,id,bb_left,bb_top,bb_width,bb_height,conf,x,y,z
                mot_lines.append(
                    f"{f_idx + 1},{tid},{x1:.2f},{y1:.2f},"
                    f"{w_box:.2f},{h_box:.2f},{score:.3f},-1,-1,-1"
                )
            f_idx += 1
    finally:
        cap.release()

    mot_log_path.write_text("\n".join(mot_lines) + "\n", encoding="utf-8")
    avg_shift = (
        float(np.mean([abs(dx) + abs(dy) for dx, dy in gmc_shifts])) if gmc_shifts else 0.0
    )
    print(
        f"[ch06/L3] BoT-SORT YAML={yaml_path.name} | frames={f_idx} | mot_rows={len(mot_lines)} "
        f"| reid_consistent={reid_matches} | avg_gmc_shift={avg_shift:.3f}px"
    )
    return yaml_path, mot_log_path


if __name__ == "__main__":
    run_botsort_reid()
