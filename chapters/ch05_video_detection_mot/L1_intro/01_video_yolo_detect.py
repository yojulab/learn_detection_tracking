# %% [markdown]
# # 01. 비디오 프레임 YOLO 탐지 파이프라인 (Video YOLO Detection)
#
# `logistics_mot.mp4` 더미 영상을 프레임 단위로 읽고 Ultralytics YOLO 모델 추론을 수행합니다.
# 오프라인 환경에서 가중치 미학습(`yolo11n.yaml`)으로 탐지 박스가 0개인 경우,
# `frame_detections.json` 사전 탐지 결과로 자동 폴백하여 프리뷰 그리드와 출력 MP4를 저장합니다.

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
from shared.draw_utils import draw_detection_boxes, save_comparison_grid
from shared.model_hub import load_yolo_model


# %%
def _load_fallback_detections(json_path: Path) -> dict[int, list[dict]]:
    """frame_detections.json을 프레임 인덱스 딕셔너리로 변환합니다."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    return {int(item["frame_idx"]): list(item["detections"]) for item in raw}


def _extract_yolo_boxes(
    result: object,
) -> tuple[list[list[float]], list[float], list[str], list[int]]:
    """Ultralytics Results 객체에서 박스/신뢰도/라벨/클래스 ID를 추출합니다."""
    boxes_obj = getattr(result, "boxes", None)
    if boxes_obj is None or len(boxes_obj) == 0:
        return [], [], [], []
    # YOLO Boxes.xyxy 텐서: (N, 4) 픽셀 좌표 [x1, y1, x2, y2], GPU일 수 있으므로 .cpu().numpy()
    xyxy = boxes_obj.xyxy.cpu().numpy().tolist()
    confs = boxes_obj.conf.cpu().numpy().tolist()
    cls_ids = [int(c) for c in boxes_obj.cls.cpu().numpy().tolist()]
    names = getattr(result, "names", {})
    labels = [str(names.get(cid, f"cls{cid}")) for cid in cls_ids]
    return xyxy, confs, labels, cls_ids


# %%
def run_video_detection(max_frames: int = 48, conf_thresh: float = 0.25) -> dict[str, object]:
    """더미 영상에 YOLO 추론(또는 JSON 폴백)을 수행하고 MP4 및 그리드를 저장합니다."""
    set_seed(42)
    dummy_dir = ensure_dummy_data()
    video_path = dummy_dir / "logistics_mot.mp4"
    det_json = dummy_dir / "frame_detections.json"
    out_dir = OUTPUT_DIR / "ch05"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 시각화 영상(MP4)과 대표 프레임 비교 그리드(PNG) 출력 경로
    out_mp4 = out_dir / "01_video_yolo_out.mp4"
    out_grid = out_dir / "01_video_yolo_grid.png"

    fallback_map = _load_fallback_detections(det_json)
    class_to_id = {"worker": 0, "box": 1, "pallet": 2}

    yolo_model = None
    try:
        # 오프라인 환경에서는 가중치 미학습 yolo11n.yaml 구조를 로드
        yolo_model = load_yolo_model(task="detect")
        print("[ch05/01] YOLO 모델 로드 완료 (오프라인 yolo11n.yaml)")
    except Exception as exc:
        print(f"[ch05/01] YOLO 로드 건너뜀 -> JSON 폴백 사용: {exc}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"비디오 열기 실패: {video_path}")

    # 원본 영상의 FPS/해상도를 그대로 유지해 출력 VideoWriter를 초기화
    fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (width, height))

    sample_indices = {0, 12, 22, 30, 38, 46}
    grid_images: list[np.ndarray] = []
    grid_titles: list[str] = []
    processed = 0
    fallback_frames = 0
    yolo_boxes_total = 0

    try:
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            boxes: list[list[float]] = []
            scores: list[float] = []
            labels: list[str] = []
            cls_ids: list[int] = []
            source = "yolo"

            if yolo_model is not None:
                results = yolo_model.predict(frame, conf=conf_thresh, verbose=False)
                if results:
                    boxes, scores, labels, cls_ids = _extract_yolo_boxes(results[0])
                    yolo_boxes_total += len(boxes)

            # YOLO 추론 박스가 0개이면 사전 생성한 frame_detections.json으로 자동 폴백
            if not boxes:
                source = "fallback"
                fallback_frames += 1
                for det in fallback_map.get(processed, []):
                    if float(det["score"]) >= conf_thresh:
                        boxes.append([float(v) for v in det["bbox"]])
                        scores.append(float(det["score"]))
                        cname = str(det["class_name"])
                        labels.append(cname)
                        cls_ids.append(class_to_id.get(cname, 0))

            vis = draw_detection_boxes(
                frame, boxes, labels=labels, scores=scores, class_ids=cls_ids
            )
            cv2.putText(
                vis,
                f"F:{processed:02d} n={len(boxes)} ({source})",
                (8, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )
            writer.write(vis)

            if processed in sample_indices:
                grid_images.append(vis)
                grid_titles.append(f"Frame {processed:02d} ({source}, n={len(boxes)})")
            processed += 1
    finally:
        cap.release()
        writer.release()

    save_comparison_grid(
        grid_images,
        grid_titles,
        out_grid,
        suptitle="Ch05-01 Video Frame Detection Preview",
        cols=3,
    )
    summary = {
        "processed_frames": processed,
        "yolo_boxes_total": yolo_boxes_total,
        "fallback_frames": fallback_frames,
        "output_mp4": str(out_mp4),
        "output_grid": str(out_grid),
    }
    print(f"[ch05/01] 완료: {summary}")
    return summary


# %%
if __name__ == "__main__":
    run_video_detection()
