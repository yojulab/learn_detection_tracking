# 실습 챕터 허브 (`chapters/`)

> 상위 루트: [README.md](../README.md) | 상세 교안 허브: [docs/README.md](../docs/README.md)

`L1_intro/`는 `# %%` 셀 기반 `.py`와 `.ipynb` 1:1 쌍으로 제공되며, `L2_practice/` 및 `L3_advanced/`는 `.py` 전용입니다.

- **L1→L2→L3 분리 이유**: 입문자가 `L1_intro/`에서 외부 모듈 의존 없이 핵심 수식·API 직관을 검증한 뒤, `L2_practice/`에서 `shared/` 재사용 구조로 리팩터링하고, `L3_advanced/`에서 불균형 데이터·분할·Re-ID·다중 스트림 같은 실전 운영 난제를 해결하도록 단계별 난이도를 분리했습니다.
- **실무 전환 시 한계**: 챕터 실습은 결정론적 더미 영상과 경량 백본을 기준으로 하므로, 실제 현장 배포 시에는 조명·가림 노이즈, 카메라 보정, GPU TensorRT/ONNX 양자화 및 데이터 라벨 검수 파이프라인을 별도로 추가해야 합니다.

## 1. 학습 흐름

```mermaid
flowchart LR
    T["Ch01-02 전이학습"] --> D["Ch03-04 객체탐지·지표"]
    D --> M["Ch05-06 MOT·추적기"]
    M --> A["Ch07 공간 분석·관제"]
```

## 2. 챕터 목록

| 챕터 | 디렉터리 | 핵심 주제 |
| :--- | :--- | :--- |
| Ch.1 | [ch01_vision_arch_hf](ch01_vision_arch_hf/README.md) | ResNet/MobileNet/ViT, HF Pipeline, `timm` 벤치마크 |
| Ch.2 | [ch02_transfer_finetuning](ch02_transfer_finetuning/README.md) | Freeze/Unfreeze, 차등 학습률, 불균형 Trainer |
| Ch.3 | [ch03_detection_metrics](ch03_detection_metrics/README.md) | IoU, NMS, PR Curve/AP, mAP@50 평가기 |
| Ch.4 | [ch04_yolo_custom_seg](ch04_yolo_custom_seg/README.md) | YOLO 추론·커스텀 학습·MLflow·Seg/RT-DETR |
| Ch.5 | [ch05_video_detection_mot](ch05_video_detection_mot/README.md) | 동영상 탐지, Conf/IoU 스윕, FPS 프로파일러 |
| Ch.6 | [ch06_kalman_sort_bytetrack](ch06_kalman_sort_bytetrack/README.md) | Kalman 2D, Hungarian, SORT vs ByteTrack, BoT-SORT |
| Ch.7 | [ch07_spatial_counting_app](ch07_spatial_counting_app/README.md) | 궤적, 다각형 침입, 가상선 카운팅, Supervision, 다중 스트림 |
