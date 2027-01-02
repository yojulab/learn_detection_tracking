"""learn_detection_tracking 더미 이동 객체 동영상·라벨·YOLO 미니 데이터셋 생성기.

생성 자산 (`data/generated/`):
1. logistics_mot.mp4         : 작업자/박스 이동 + 가림 교차 + 침입 구역/카운팅 라인 통과 영상
2. logistics_cam2.mp4        : 다중 스트림(Ch.7) 테스트용 2번 카메라 영상
3. frame_detections.json     : 프레임별 예측 박스 (가림 구간 저신뢰 포함 — SORT/ByteTrack 비교용)
4. gt_eval_targets.json      : Ch.3 mAP@50 평가용 정답 JSON
5. gt_eval_preds.json        : Ch.3 mAP@50 평가용 예측 JSON
6. yolo_mini_dataset/        : 128x128 합성 이미지(train 8 / val 4) + YOLO TXT + data.yaml
7. yolo_mini_seg/            : 인스턴스 분할(Polygon) 테스트용 미니 데이터셋
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

OUT_DIR = Path(__file__).resolve().parent / "generated"


def _render_mot_video(
    out_path: Path,
    fps: int = 12,
    n_frames: int = 48,
    size: tuple[int, int] = (240, 320),
    cam_label: str = "CAM1",
) -> list[dict]:
    """이동 도형 3개(교차 가림 포함)를 렌더링하고 프레임별 탐지 JSON을 반환합니다."""
    # size는 (높이 H, 너비 W) 순서이며 cv2.VideoWriter는 (W, H) 순서를 요구
    h, w = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter 열기 실패: {out_path}")

    detections_per_frame: list[dict] = []
    try:
        for f in range(n_frames):
            # 프레임 버퍼: (H, W, 3) uint8 BGR 회색 배경
            frame = np.full((h, w, 3), 42, dtype=np.uint8)
            # 40px 간격 바닥 격자 (움직임 속도 체감용)
            for x in range(0, w, 40):
                cv2.line(frame, (x, 0), (x, h), (58, 62, 68), 1)
            for y in range(0, h, 40):
                cv2.line(frame, (0, y), (w, y), (58, 62, 68), 1)

            # 객체 1 (worker): 좌 -> 우 이동 (가림 구간 f=20..25에서 저신뢰 0.25로 하향)
            x1 = 20 + f * 5
            y1 = 90
            box1 = [x1, y1, x1 + 36, y1 + 48]  # xyxy 픽셀 좌표
            conf1 = 0.25 if 20 <= f <= 25 else 0.90

            # 객체 2 (box): 우 -> 좌 이동 (worker와 교차 통과)
            x2 = max(10, 260 - f * 4)
            y2 = 105
            box2 = [x2, y2, x2 + 40, y2 + 38]
            conf2 = 0.88

            # 객체 3 (pallet): 하단 구역 대각선/사인파 진입
            x3 = 60 + f * 3
            y3 = 175 - int(np.sin(f / 8.0) * 18)
            box3 = [x3, y3, x3 + 34, y3 + 34]
            conf3 = 0.84

            objs = [
                (1, "worker", box1, conf1, (60, 200, 90)),
                (2, "box", box2, conf2, (30, 165, 240)),
                (3, "pallet", box3, conf3, (220, 110, 60)),
            ]
            frame_dets = []
            for gt_id, cls_name, box, conf, color in objs:
                bx1, by1, bx2, by2 = [int(v) for v in box]
                if bx2 > 0 and bx1 < w:
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, -1)
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (240, 240, 240), 1)
                    frame_dets.append(
                        {
                            "gt_id": gt_id,
                            "class_name": cls_name,
                            "bbox": [bx1, by1, bx2, by2],
                            "score": conf,
                        }
                    )
            cv2.putText(
                frame,
                f"{cam_label} F:{f:02d}",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
            )
            writer.write(frame)
            detections_per_frame.append({"frame_idx": f, "detections": frame_dets})
    finally:
        # 예외가 발생하더라도 비디오 파일 핸들을 닫아 손상(moov atom 누락)을 방지
        writer.release()
    return detections_per_frame


def _write_map_eval_json(out_dir: Path) -> None:
    """Ch.3 mAP@50 평가기용 정답/예측 JSON을 생성합니다."""
    # bbox 형식: [x1, y1, x2, y2] 픽셀 좌표
    targets = [
        {"image_id": "img1", "category_id": 0, "bbox": [20, 20, 80, 90]},
        {"image_id": "img1", "category_id": 1, "bbox": [120, 40, 180, 100]},
        {"image_id": "img2", "category_id": 0, "bbox": [40, 50, 100, 120]},
        {"image_id": "img2", "category_id": 2, "bbox": [150, 100, 210, 160]},
    ]
    preds = [
        {"image_id": "img1", "category_id": 0, "bbox": [22, 22, 82, 92], "score": 0.92},
        {"image_id": "img1", "category_id": 0, "bbox": [200, 200, 240, 240], "score": 0.40},  # FP
        {"image_id": "img1", "category_id": 1, "bbox": [124, 42, 182, 102], "score": 0.87},
        {"image_id": "img2", "category_id": 0, "bbox": [42, 52, 98, 118], "score": 0.89},
        {"image_id": "img2", "category_id": 2, "bbox": [155, 102, 208, 158], "score": 0.78},
    ]
    (out_dir / "gt_eval_targets.json").write_text(json.dumps(targets, indent=2), encoding="utf-8")
    (out_dir / "gt_eval_preds.json").write_text(json.dumps(preds, indent=2), encoding="utf-8")


def _write_yolo_mini_datasets(out_dir: Path) -> None:
    """Ultralytics YOLO 탐지/분할 최소 학습용 미니 데이터셋을 생성합니다."""
    rng = np.random.default_rng(42)
    classes = ["worker", "box", "pallet"]
    colors = [(60, 200, 90), (30, 165, 240), (220, 110, 60)]

    for ds_name, is_seg in (("yolo_mini_dataset", False), ("yolo_mini_seg", True)):
        root = out_dir / ds_name
        for split, n in (("train", 8), ("val", 4)):
            img_dir = root / "images" / split
            lbl_dir = root / "labels" / split
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(n):
                size = 128
                img = rng.integers(30, 65, size=(size, size, 3), dtype=np.uint8)
                lines = []
                for cid in range(2):
                    x1 = int(rng.integers(10, 60))
                    y1 = int(rng.integers(10, 60))
                    bw = int(rng.integers(28, 48))
                    bh = int(rng.integers(28, 48))
                    x2, y2 = min(size - 4, x1 + bw), min(size - 4, y1 + bh)
                    cv2.rectangle(img, (x1, y1), (x2, y2), colors[cid], -1)
                    if is_seg:
                        # YOLO-Seg 라벨: class_id + 정규화 다각형 꼭짓점 (x1 y1 x2 y2 ...)
                        pts = [
                            x1 / size,
                            y1 / size,
                            x2 / size,
                            y1 / size,
                            x2 / size,
                            y2 / size,
                            x1 / size,
                            y2 / size,
                        ]
                        lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in pts))
                    else:
                        # YOLO 탐지 라벨: class_id + 정규화 중심/크기 (cx cy w h in [0, 1])
                        cx = ((x1 + x2) / 2.0) / size
                        cy = ((y1 + y2) / 2.0) / size
                        nw = (x2 - x1) / size
                        nh = (y2 - y1) / size
                        lines.append(f"{cid} {cx:.5f} {cy:.5f} {nw:.5f} {nh:.5f}")
                cv2.imwrite(str(img_dir / f"{split}_{idx:02d}.jpg"), img)
                (lbl_dir / f"{split}_{idx:02d}.txt").write_text(
                    "\n".join(lines) + "\n", encoding="utf-8"
                )

        # Ultralytics 데이터셋 설정 파일 (절대경로 path + 상대 train/val + names)
        data_yaml = {
            "path": str(root.resolve()),
            "train": "images/train",
            "val": "images/val",
            "names": {i: name for i, name in enumerate(classes)},
        }
        (root / "data.yaml").write_text(
            yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
        )


def generate_dummy_video() -> Path:
    """learn_detection_tracking의 모든 더미 영상과 JSON/YOLO 데이터셋을 생성합니다."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dets = _render_mot_video(OUT_DIR / "logistics_mot.mp4", cam_label="CAM1")
    _render_mot_video(OUT_DIR / "logistics_cam2.mp4", n_frames=36, cam_label="CAM2")
    (OUT_DIR / "frame_detections.json").write_text(json.dumps(dets, indent=2), encoding="utf-8")
    _write_map_eval_json(OUT_DIR)
    _write_yolo_mini_datasets(OUT_DIR)
    return OUT_DIR


def main() -> None:
    out = generate_dummy_video()
    print(f"[generate_dummy_video] 완료: {out}")


if __name__ == "__main__":
    main()
