# Chapter 05. 비디오 객체탐지 & MOT 기초

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch05_video_detection_mot.md](../../docs/ch05_video_detection_mot.md)

정지 이미지 탐지에서 동영상 프레임 스트림 추론으로 확장하고, `conf`/`iou` 임계값 튜닝과 Stateless 탐지 vs 영속 Track ID 추적의 차이를 학습합니다.

## 1. 학습 파이프라인

```mermaid
flowchart LR
    V["logistics_mot.mp4"] --> L1["L1_intro: 프레임 탐지 · 임계값 스윕 · Detect vs Track"]
    L1 --> L2["L2_practice: 임계값 vs 박스 수 · FPS 프로파일러"]
    L2 --> OUT["output/ch05: MP4 · PNG · CSV · Markdown"]
```

## 2. 하위 모듈 구성

| 단계 | 디렉터리 | 핵심 스크립트 | 설명 |
| :--- | :--- | :--- | :--- |
| 입문 | [L1_intro](./L1_intro/README.md) | `01_video_yolo_detect.py`, `02_conf_iou_threshold.py`, `03_detect_vs_track.py` | 비디오 루프, NMS 임계값 스윕, Stateless 탐지 vs 영속 ID 비교 |
| 실습 | [L2_practice](./L2_practice/README.md) | `threshold_fps_profiler.py` | `conf`/`iou` 조합별 평균 박스 수·가림 구간 재현율·지연시간(FPS) 측정 |

## 3. 관련 이론 문서

- [Ch.05 교안 및 해설](../../docs/ch05_video_detection_mot.md)
