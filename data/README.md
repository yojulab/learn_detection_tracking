# 더미 영상·데이터 허브 (`data/`)

> 상위 루트: [README.md](../README.md) | 실습 코드 허브: [chapters/README.md](../chapters/README.md)

외부 영상이나 대용량 데이터셋 없이 Ch.3~Ch.7을 즉시 검증할 수 있도록 `generate_dummy_video.py`가 합성 자산을 생성합니다.

## 1. 데이터 생성 파이프라인

```mermaid
flowchart LR
    GEN["generate_dummy_video.py"] --> V1["logistics_mot.mp4 / cam2"]
    GEN --> JSON["frame_detections / gt_eval JSON"]
    GEN --> YOLO["yolo_mini_dataset / seg"]
```

## 2. 주요 산출물

| 산출물 | 용도 | 생성 스크립트 |
| :--- | :--- | :--- |
| `generated/logistics_mot.mp4` | MOT 탐지·가림 추적·구역 침입 실습 | [generate_dummy_video.py](generate_dummy_video.py) |
| `generated/logistics_cam2.mp4` | 다중 스트림 동시 관제 실습 | [generate_dummy_video.py](generate_dummy_video.py) |
| `generated/frame_detections.json` | SORT vs ByteTrack 결정론적 비교 | [generate_dummy_video.py](generate_dummy_video.py) |
| `generated/yolo_mini_dataset/` | YOLO 1-epoch 최소 학습 검증 | [generate_dummy_video.py](generate_dummy_video.py) |
