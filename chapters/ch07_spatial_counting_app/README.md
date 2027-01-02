# Chapter 07. 공간 분석 · 카운팅 & 다중 스트림 응용

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch07_spatial_counting_app.md](../../docs/ch07_spatial_counting_app.md)

추적 ID의 궤적 시각화부터 다각형 ROI 침입 감지, 가상 선분 In/Out 카운팅, `supervision` 라이브러리 연동, 그리고 `ThreadPoolExecutor` 기반 다중 카메라 병렬 모니터링까지 구현합니다.

## 1. 학습 파이프라인

```mermaid
flowchart LR
    L1["L1_intro: 궤적 · 다각형 ROI · 선분 카운터"] --> L2["L2_practice: supervision PolygonZone/LineZone"]
    L2 --> L3["L3_advanced: 다중 스트림 병렬 모니터링"]
```

## 2. 하위 모듈 구성

| 단계 | 디렉터리 | 핵심 스크립트 | 설명 |
| :--- | :--- | :--- | :--- |
| 입문 | [L1_intro](./L1_intro/README.md) | `01_trajectory_drawing.py`, `02_roi_polygon_intrusion.py`, `03_line_crossing_counter.py` | 궤적 버퍼, `cv2.pointPolygonTest`, 선분 방향 부호 카운팅 |
| 실습 | [L2_practice](./L2_practice/README.md) | `supervision_zone_monitor.py` | `supervision` `PolygonZone` / `LineZone` 이벤트 로깅 |
| 심화 | [L3_advanced](./L3_advanced/README.md) | `multi_stream_monitor.py` | `CAM1` / `CAM2` 동시 처리 및 통합 JSON 로그 |

## 3. 관련 이론 문서

- [Ch.07 교안 및 해설](../../docs/ch07_spatial_counting_app.md)
