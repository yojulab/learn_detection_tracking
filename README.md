# 전이학습·객체탐지 & 실시간 트래킹 (`learn_detection_tracking`)

제조 공정 작업자·부품 탐지 및 물류 CCTV 다중 객체 추적을 주제로 **PyTorch · Hugging Face · timm · Ultralytics YOLO · Kalman/SORT/ByteTrack · Supervision** 실습 코드와 교안을 제공합니다.

## 🌐 인터랙티브 웹 PPT (GitHub Pages)

- **홈 포털**: https://yojulab.github.io/learn_detection_tracking/ ([`docs/index.html`](docs/index.html))
- **프롤로그 (4장)**: https://yojulab.github.io/learn_detection_tracking/prologue.html ([`docs/prologue.html`](docs/prologue.html))
- **메인 강의 본편 (3 Parts · 7 Chapters · 36장)**: https://yojulab.github.io/learn_detection_tracking/lecture.html ([`docs/lecture.html`](docs/lecture.html))
- **발표자 창 (실시간 동기화)**: https://yojulab.github.io/learn_detection_tracking/presenter.html ([`docs/presenter.html`](docs/presenter.html))

```mermaid
flowchart LR
    A["Ch01 비전 백본·HF"] --> B["Ch02 전이학습·Fine-tuning"]
    B --> C["Ch03 IoU·NMS·mAP@50"]
    C --> D["Ch04 YOLO·Seg·RT-DETR"]
    D --> E["Ch05 비디오 탐지·MOT"]
    E --> F["Ch06 Kalman·SORT·ByteTrack"]
    F --> G["Ch07 공간 분석·관제"]
```

## 챕터 구성

| 챕터 | 주제 | `L1_intro` (`.py`+`.ipynb`) | `L2_practice` | `L3_advanced` | 교안 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| [ch01_vision_arch_hf](chapters/ch01_vision_arch_hf/README.md) | 대표 비전 아키텍처와 HF Pipeline | 3 | 2 | - | [docs/ch01](docs/ch01_vision_arch_hf.md) |
| [ch02_transfer_finetuning](chapters/ch02_transfer_finetuning/README.md) | 전이학습과 Fine-tuning | 2 | 2 | 1 | [docs/ch02](docs/ch02_transfer_finetuning.md) |
| [ch03_detection_metrics](chapters/ch03_detection_metrics/README.md) | 객체탐지 원리와 평가지표 | 3 | 2 | - | [docs/ch03](docs/ch03_detection_metrics.md) |
| [ch04_yolo_custom_seg](chapters/ch04_yolo_custom_seg/README.md) | YOLO 커스텀 학습과 분할 | 3 | 2 | 1 | [docs/ch04](docs/ch04_yolo_custom_seg.md) |
| [ch05_video_detection_mot](chapters/ch05_video_detection_mot/README.md) | 동영상 탐지와 MOT 기초 | 3 | 1 | - | [docs/ch05](docs/ch05_video_detection_mot.md) |
| [ch06_kalman_sort_bytetrack](chapters/ch06_kalman_sort_bytetrack/README.md) | 칼만 필터·SORT·ByteTrack·BoT-SORT | 3 | 1 | 1 | [docs/ch06](docs/ch06_kalman_sort_bytetrack.md) |
| [ch07_spatial_counting_app](chapters/ch07_spatial_counting_app/README.md) | 공간 분석·카운팅·실시간 관제 | 3 | 1 | 1 | [docs/ch07](docs/ch07_spatial_counting_app.md) |

## 빠른 실행 가이드

| 단계 | 명령 | 설명 |
| :--- | :--- | :--- |
| 1. 더미 영상·데이터 생성 | `python data/generate_dummy_video.py` | 이동 객체 MP4·탐지 JSON·YOLO 미니 데이터셋 생성 |
| 2. 린트 검사 | `ruff check .` | 정적 코드 품질 점검 |
| 3. 통합 검증 | `pytest -v` | IoU/NMS/mAP 단위 테스트 + 헤드리스 스모크 검증 |

## 디렉터리 안내

| 경로 | 역할 |
| :--- | :--- |
| [chapters/](chapters/README.md) | 전체 7개 챕터 실습 코드 및 단계별 README |
| [docs/](docs/README.md) | Ch.1~Ch.7 상세 이론·평가 대비 교안 |
| [shared/](shared/README.md) | 공통 설정, 시각화, 지표/트래커 코어, 오프라인 모델 허브 |
| [data/](data/README.md) | 더미 물류 영상·라벨·YOLO 미니 데이터셋 생성기 |
| [dockers/](dockers/README.md) | Part 2 공통 Docker Compose 실행 가이드 |
| [etc/](etc/README.md) | 기존 레거시 챕터·공유 모듈·데이터 보관소 |
