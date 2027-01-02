# Chapter 05 교안: 비디오 객체탐지 & MOT 기초

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 |
| :--- | :--- | :--- | :--- |
| **비디오 프레임 탐지 루프** | CCTV·컨베이어 연속 영상 실시간 추론 | 정지 이미지 단발 추론은 드롭·지연 미반영 → 캡처/추론/인코딩 표준화 | Stateless 추론이라 프레임 간 동일 객체 ID 유지 불가 |
| **`conf`/`iou` 스윕 · FPS 프로파일러** | 야간·혼잡 현장별 최적 임계값과 FPS SLA 도출 | 기본값 고정 시 가림 누락·오탐 폭주 → 정량 스윕으로 균형점 선정 | 단일 임계값만으로는 가림 순간 저신뢰 박스 손실 → Ch.6 ByteTrack |
| **Detect vs Track 비교** | 물류 화물·출입 인원 중복 카운팅 방지 | 프레임별 박스 합산은 중복 계수 → 영속 Track ID 필요성 입증 | 단순 IoU 연결은 교차·가림 시 ID Switch 빈발 → Kalman/ByteTrack 필수 |

## 1. 학습 목표

- 정지 이미지 추론을 비디오 프레임 스트림 파이프라인(`cv2.VideoCapture` → 추론 → `cv2.VideoWriter`)으로 확장합니다.
- `conf_thresh`와 `iou_thresh`가 검출 박스 수, 중복 제거(NMS), 가림 구간 재현율 및 지연시간(FPS)에 미치는 영향을 정량화합니다.
- 매 프레임 독립적으로 수행하는 Stateless 탐지와 영속 `track_id`를 유지하는 다중 객체 추적(MOT)의 차이를 이해합니다.

## 2. 핵심 아키텍처

```mermaid
flowchart LR
    CAP["cv2.VideoCapture"] --> DET["YOLO / JSON Fallback Detect"]
    DET --> NMS["conf / iou Threshold & NMS"]
    NMS --> TRK["Stateless Index vs Persistent Track ID"]
    TRK --> OUT["MP4 · Grid · CSV · Markdown"]
```

## 3. 임계값 트레이드오프 요약

| 파라미터 | 낮게 설정할 때 | 높게 설정할 때 | 트래킹 권장 방향 |
| :--- | :--- | :--- | :--- |
| `conf_thresh` | 저신뢰 가림 객체까지 보존(FP 증가 가능) | 오탐 감소, 가림 구간 미탐(FN) 증가 | ByteTrack 2단계 매칭을 위해 저신뢰 후보 보존 |
| `iou_thresh` (NMS) | 밀집 객체까지 강하게 병합(Recall 저하) | 중복 박스 잔존 가능 | 장면 밀집도에 맞춰 `0.45~0.65` 스윕 후 선택 |

## 4. 실습 파일 안내

| 단계 | 파일 | 핵심 내용 |
| :--- | :--- | :--- |
| L1 | [01_video_yolo_detect.py](../chapters/ch05_video_detection_mot/L1_intro/01_video_yolo_detect.py) | 오프라인 안전 YOLO 추론 및 JSON 폴백 영상 저장 |
| L1 | [02_conf_iou_threshold.py](../chapters/ch05_video_detection_mot/L1_intro/02_conf_iou_threshold.py) | `conf`/`iou` 히트맵 및 가림 구간 유지량 분석 |
| L1 | [03_detect_vs_track.py](../chapters/ch05_video_detection_mot/L1_intro/03_detect_vs_track.py) | 박스 순서 셔플 시 Stateless 탐지 vs 영속 ID 비교 |
| L2 | [threshold_fps_profiler.py](../chapters/ch05_video_detection_mot/L2_practice/threshold_fps_profiler.py) | 임계값 조합별 평균 박스 수·지연시간·FPS CSV/MD 생성 |

## 5. 다음 단계

- [Chapter 06 교안: Kalman Filter, SORT, ByteTrack & BoT-SORT](./ch06_kalman_sort_bytetrack.md)
