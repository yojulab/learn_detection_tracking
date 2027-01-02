# 전이학습·객체탐지 & 실시간 트래킹 (`learn_detection_tracking`)

> **AI 엔지니어 취업 준비생 대상 실전 강의 실습 저장소 & 교안 · GitHub Pages 웹 PPT**  
> 대표 비전 아키텍처·전이학습 → IoU·NMS·mAP@50 탐지 평가지표 → YOLO 커스텀·분할·RT-DETR → 비디오 MOT·칼만 필터·SORT/ByteTrack/BoT-SORT·공간 관제까지 **단일 저장소 완주 구조**로 구성했습니다.

- **웹 PPT (GitHub Pages)**: [홈 포털](https://yojulab.github.io/learn_detection_tracking/) · [프롤로그 (4장)](https://yojulab.github.io/learn_detection_tracking/prologue.html) · [메인 강의 (36장)](https://yojulab.github.io/learn_detection_tracking/lecture.html) · [발표자 창](https://yojulab.github.io/learn_detection_tracking/presenter.html)
- **도메인 컨텍스트**: 제조 공정 작업자·부품 탐지 및 물류 CCTV 다중 객체 추적(MOT)·구역 침입/통과 카운팅
- **주요 기술 스택**: PyTorch · Hugging Face · `timm` · Ultralytics YOLO · Kalman/SORT/ByteTrack/BoT-SORT · Supervision · MLflow SQLite
- **이전 저장소 자산**: 기존 레거시 챕터·공유 유틸리티·데이터는 [`etc/README.md`](./etc/README.md)에 안전하게 아카이브했습니다.

---

## 1. 전체 학습 아키텍처

```mermaid
flowchart LR
    C1["Ch.1 비전 백본·HF"] --> C2["Ch.2 전이학습·튜닝"]
    C2 --> C3["Ch.3 IoU·NMS·mAP@50"]
    C3 --> C4["Ch.4 YOLO·Seg·RT-DETR"]
    C4 --> C5["Ch.5 비디오 탐지·MOT"]
    C5 --> C6["Ch.6 Kalman·SORT·ByteTrack"]
    C6 --> C7["Ch.7 공간 분석·관제"]
```

```mermaid
flowchart TD
    L1["L1_intro: .py + .ipynb (Colab 단독 실행)"] --> L2["L2_practice: .py 전용 (shared 모듈화·검증)"]
    L2 --> L3["L3_advanced: .py 전용 (불균형·Seg/RT-DETR·BoT-SORT·다중 스트림)"]
```

---

## 2. 표준 디렉터리 구조 및 허브 문서

| 경로 | 허브 안내 | 역할 |
| :--- | :--- | :--- |
| `chapters/` | [chapters/README.md](./chapters/README.md) | `ch01`~`ch07` 및 하위 `L1_intro`/`L2_practice`/`L3_advanced` 전체 코드 |
| `docs/` | [docs/README.md](./docs/README.md) | `ch01`~`ch07` Markdown 교안 및 인터랙티브 GitHub Pages 웹 PPT |
| `shared/` | [shared/README.md](./shared/README.md) | 공통 설정(`config.py`), 시각화(`draw_utils.py`), 지표/트래커(`metrics_core.py`), 모델 허브(`model_hub.py`) |
| `data/` | [data/README.md](./data/README.md) | 더미 물류 영상·라벨·YOLO 미니 데이터셋 생성기 및 산출물(`generated/`) |
| `dockers/` | [dockers/README.md](./dockers/README.md) | standalone `Dockerfile` + 공통 `docker-compose.yml` 실행 가이드 |
| `etc/` | [etc/README.md](./etc/README.md) | 이전 레거시 챕터·공유 모듈·데이터 아카이브 |
| `tests/` | `tests/test_dod.py` | IoU/NMS/mAP 단위 테스트·노트북 1:1·README 다이어그램·내부 링크·웹 PPT·스모크 DoD 검증 |

---

## 3. 챕터별 교안 및 실습 코드 맵

| 챕터 | 챕터 안내 (`README.md`) | 교안 (`docs/`) | `L1_intro/` (`.py`+`.ipynb`) | `L2_practice/` (`.py`) | `L3_advanced/` (`.py`) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **Ch.1** | [ch01_vision_arch_hf](./chapters/ch01_vision_arch_hf/README.md) | [교안](./docs/ch01_vision_arch_hf.md) | [3쌍](./chapters/ch01_vision_arch_hf/L1_intro/README.md) | [2개](./chapters/ch01_vision_arch_hf/L2_practice/README.md) | - |
| **Ch.2** | [ch02_transfer_finetuning](./chapters/ch02_transfer_finetuning/README.md) | [교안](./docs/ch02_transfer_finetuning.md) | [2쌍](./chapters/ch02_transfer_finetuning/L1_intro/README.md) | [2개](./chapters/ch02_transfer_finetuning/L2_practice/README.md) | [불균형 Trainer](./chapters/ch02_transfer_finetuning/L3_advanced/README.md) |
| **Ch.3** | [ch03_detection_metrics](./chapters/ch03_detection_metrics/README.md) | [교안](./docs/ch03_detection_metrics.md) | [3쌍](./chapters/ch03_detection_metrics/L1_intro/README.md) | [2개](./chapters/ch03_detection_metrics/L2_practice/README.md) | - |
| **Ch.4** | [ch04_yolo_custom_seg](./chapters/ch04_yolo_custom_seg/README.md) | [교안](./docs/ch04_yolo_custom_seg.md) | [3쌍](./chapters/ch04_yolo_custom_seg/L1_intro/README.md) | [2개](./chapters/ch04_yolo_custom_seg/L2_practice/README.md) | [Seg·RT-DETR](./chapters/ch04_yolo_custom_seg/L3_advanced/README.md) |
| **Ch.5** | [ch05_video_detection_mot](./chapters/ch05_video_detection_mot/README.md) | [교안](./docs/ch05_video_detection_mot.md) | [3쌍](./chapters/ch05_video_detection_mot/L1_intro/README.md) | [1개](./chapters/ch05_video_detection_mot/L2_practice/README.md) | - |
| **Ch.6** | [ch06_kalman_sort_bytetrack](./chapters/ch06_kalman_sort_bytetrack/README.md) | [교안](./docs/ch06_kalman_sort_bytetrack.md) | [3쌍](./chapters/ch06_kalman_sort_bytetrack/L1_intro/README.md) | [1개](./chapters/ch06_kalman_sort_bytetrack/L2_practice/README.md) | [BoT-SORT·Re-ID](./chapters/ch06_kalman_sort_bytetrack/L3_advanced/README.md) |
| **Ch.7** | [ch07_spatial_counting_app](./chapters/ch07_spatial_counting_app/README.md) | [교안](./docs/ch07_spatial_counting_app.md) | [3쌍](./chapters/ch07_spatial_counting_app/L1_intro/README.md) | [1개](./chapters/ch07_spatial_counting_app/L2_practice/README.md) | [다중 스트림](./chapters/ch07_spatial_counting_app/L3_advanced/README.md) |

---

## 4. 설치 및 실행 가이드

### 의존성 설치 & 더미 데이터 생성
```bash
pip install -r requirements.txt
python data/generate_dummy_video.py
python chapters/ch01_vision_arch_hf/L1_intro/01_cnn_vit_overview.py
python chapters/ch03_detection_metrics/L2_practice/map50_evaluator.py
python chapters/ch06_kalman_sort_bytetrack/L2_practice/sort_vs_bytetrack_compare.py
python chapters/ch07_spatial_counting_app/L3_advanced/multi_stream_monitor.py
```

### Jupytext 변환 및 자동 검증 (DoD)
```bash
ruff check .
jupytext --to ipynb chapters/ch*/L1_intro/*.py
python -m compileall -q shared chapters tests
pytest -v
```
