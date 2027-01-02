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

### 기술 도입 이유 · 실무 분야 및 단계별 한계 극복 흐름

| 챕터 | 사용 이유 및 적용 분야·업무 예시 | 이전 단계의 미해결 한계 | 본 챕터의 해결점 | 남은 한계 · 다음 연결 |
| :--- | :--- | :--- | :--- | :--- |
| **Ch.1** 비전 백본·HF | 제조 불량 분류, 물류 화물 상태 판별, 엣지 카메라 추론 속도 선정(`timm`/HF) | 수작업 특징(HOG/SIFT)과 단순 MLP는 조명·각도 변화와 고해상도 이미지 일반화가 어려움 | CNN(ResNet/MobileNet)과 ViT 백본 비교·HF Pipeline·`timm` 벤치마크로 목적별 모델 즉시 선정 | ImageNet 범용 가중치만으로는 현장 특수 불량 클래스 구분 불가 → **Ch.2 전이학습** |
| **Ch.2** 전이학습·튜닝 | 소량 불량(수십~수백 장) 반도체·배터리 외관 검사, 의료 X-ray 희귀 병변 분류 | 처음부터 학습 시 소량 데이터에서 심각한 과적합과 긴 학습 시간 발생 | Freeze/Unfreeze, 차등 학습률, 클래스 불균형 Weighted/Focal Trainer로 소량 데이터 고성능 달성 | 이미지 단위 분류만 가능해 결함·부품의 **위치·개수(다중 객체)** 파악 불가 → **Ch.3 탐지 지표** |
| **Ch.3** IoU·NMS·mAP@50 | 다중 부품·차량·보행자 탐지 모델 검수, 중복 박스 제거 및 납품 품질(mAP) 기준 합의 | 분류 Accuracy만으로는 박스 위치 오차와 동일 객체 중복 예측을 평가·제어할 수 없음 | IoU 매칭, NMS 중복 제거, Precision-Recall 곡선 및 mAP@50 정량 평가 코어 확립 | 지표·후처리 수식만으로는 실시간 영상에서 박스를 직접 생성 불가 → **Ch.4 YOLO/RT-DETR** |
| **Ch.4** YOLO·Seg·RT-DETR | PCB 미세 결함 위치·윤곽 검출, 교통 차량·보행자 실시간 탐지, MLOps 실험 관리 | 2-Stage 탐지기(R-CNN 계열)는 추론이 느려 실시간 라인에 부적합, 박스만으로는 면적 정밀도 부족 | 단일 단계 YOLO 커스텀 학습, YOLO-Seg 윤곽 분할, RT-DETR 글로벌 어텐션 및 MLflow SQLite 추적 | 단일 정지 프레임 추론은 **프레임 간 객체 동일성(ID)** 을 유지하지 못함 → **Ch.5 비디오 탐지** |
| **Ch.5** 비디오 탐지·MOT | CCTV·공정 카메라 연속 스트림 추론, 추론 FPS 병목 진단 및 임계값(Conf/IoU) 튜닝 | 정지 이미지 기준 튜닝을 영상에 그대로 적용하면 ID 깜빡임·누락·FPS 드롭이 빈발 | 동영상 파이프라인, Conf/IoU 스윕, FPS 프로파일러로 실시간 처리 안정성 확보 | 프레임별 독립 탐지는 가림(Occlusion)·교차 시 ID가 수시로 바뀜 → **Ch.6 Kalman/ByteTrack** |
| **Ch.6** Kalman·SORT·ByteTrack | 물류 컨베이어 화물 연속 추적, 도심 보행자·차량 다중 추적(MOT) 및 장기 가림 보완 | 단순 프레임 간 IoU 매칭과 SORT는 **저신뢰 가림 박스 탈락** 및 급가속/교차 시 ID Switch 유발 | Kalman 상태 예측 + Hungarian 최적 할당 + ByteTrack 2단계 매칭(BoT-SORT·Re-ID 확장) | 추적 ID와 궤적 좌표만으로는 **수량·침입·체류 시간** 같은 업무 이벤트 미산출 → **Ch.7 공간 관제** |
| **Ch.7** 공간 분석·관제 | 물류 컨베이어 수량 카운팅, 위험 구역 ROI 침입 관제, 다중 CCTV 통합 알림 대시보드 | 개별 트래커 출력(좌표 리스트)은 현장 안전·물류 운영자가 즉시 활용할 경보·KPI가 아님 | 궤적 버퍼, 다각형 침입 감지, 가상선 양방향 카운팅, Supervision·다중 스트림 통합 관제 | 실제 운영에서는 조명 급변·카메라 흔들림·도메인 시프트·Re-ID DB 연동·알림 중복 억제(Cooldown) 보강 필요 |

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
