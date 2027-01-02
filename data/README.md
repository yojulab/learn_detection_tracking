# 더미 영상·데이터 허브 (`data/`)

> 상위 루트: [README.md](../README.md) | 실습 코드 허브: [chapters/README.md](../chapters/README.md)

외부 영상이나 대용량 데이터셋 없이 Ch.3~Ch.7을 즉시 검증할 수 있도록 `generate_dummy_video.py`가 합성 자산을 생성합니다.

- **합성 영상·라벨 사용 이유**: 수 GB의 실제 CCTV·제조 불량 영상은 저작권·개인정보·다운로드 지연 문제가 있어, 결정론적 합성 영상(`logistics_mot.mp4`, `logistics_cam2.mp4`)과 고정 검출 JSON으로 누구나 동일하게 가림·교차·ROI 침입·mAP@50을 재현하도록 구성했습니다.
- **실무 전환 시 한계**: 합성 데이터는 배경이 단순하고 조명 급변·모션 블러·비정형 반사·카메라 흔들림(CMC)이 적어 실제 현장보다 지표가 과대평가될 수 있습니다. 현업 배포 전 반드시 실제 현장 영상(Label Studio 등 검수 라벨)과 야간·악천후·혼잡 구간으로 재검증해야 합니다.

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
