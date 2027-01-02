# 교안·웹 PPT 허브 (`docs/`)

> 상위 루트: [README.md](../README.md) | 실습 코드 허브: [chapters/README.md](../chapters/README.md)

평가 대비 핵심 항목(Freeze/Unfreeze, IoU, NMS, Precision-Recall, mAP@50)과 최신 MOT 트래킹 이론을 정리한 교안 및 인터랙티브 웹 PPT 모음입니다.

- **교안·웹 PPT 분리 이유**: 이론·수식의 배경과 현업 적용 사례(소량 불량 전이학습, 다중 부품·차량 탐지, 물류 컨베이어 카운팅·위험 구역 ROI 관제)는 Markdown 교안으로 깊이 있게 확인하고, 강의·복습 시에는 1920x1080 웹 PPT와 순수 SVG 인터랙티브 시각화로 핵심 한계 극복 흐름을 직관적으로 파악하기 위함입니다.
- **실무 한계·보완**: 정적 교안·SVG 도식은 이상적 조건(고정 카메라·명확한 경계)을 가정하므로, 실제 현장 설계 시에는 각 교안의 ‘한계와 보완’ 표에 명시된 가림·저신뢰·도메인 시프트 대응 전략을 실습 코드(`chapters/`)와 함께 점검해야 합니다.

- **웹 PPT 홈 포털**: [index.html](index.html) (배포: https://yojulab.github.io/learn_detection_tracking/)
- **프롤로그 (4장)**: [prologue.html](prologue.html)
- **메인 강의 본편 (36장)**: [lecture.html](lecture.html)
- **발표자 창**: [presenter.html](presenter.html)

## 1. 교안 구성 흐름

```mermaid
flowchart LR
    D1["Ch01-02 아키텍처·전이"] --> D2["Ch03-04 탐지·YOLO"]
    D2 --> D3["Ch05-07 MOT·공간관제"]
```

## 2. 챕터별 교안 목록

| 문서 | 대상 챕터 | 주요 내용 |
| :--- | :--- | :--- |
| [ch01_vision_arch_hf.md](ch01_vision_arch_hf.md) | Ch.1 | CNN vs ViT, Hugging Face Pipeline, `timm` 백본 |
| [ch02_transfer_finetuning.md](ch02_transfer_finetuning.md) | Ch.2 | Feature Extraction, Unfreeze, 차등 학습률 |
| [ch03_detection_metrics.md](ch03_detection_metrics.md) | Ch.3 | IoU, NMS, Precision-Recall, AP, mAP@50 |
| [ch04_yolo_custom_seg.md](ch04_yolo_custom_seg.md) | Ch.4 | YOLO 커스텀 학습, MLflow, YOLO-Seg/RT-DETR |
| [ch05_video_detection_mot.md](ch05_video_detection_mot.md) | Ch.5 | 동영상 프레임 탐지, 임계값 트레이드오프 |
| [ch06_kalman_sort_bytetrack.md](ch06_kalman_sort_bytetrack.md) | Ch.6 | 칼만 필터, 헝가리안 매칭, SORT/ByteTrack/BoT-SORT |
| [ch07_spatial_counting_app.md](ch07_spatial_counting_app.md) | Ch.7 | 궤적, ROI 침입, 카운팅 라인, Supervision 관제 |
