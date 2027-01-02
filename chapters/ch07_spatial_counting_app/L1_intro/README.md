# Chapter 07 — L1_intro (입문)

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch07_spatial_counting_app.md](../../../docs/ch07_spatial_counting_app.md)

객체 추적 결과를 비즈니스 이벤트로 변환하는 핵심 기하 연산 3가지(궤적 버퍼, 다각형 포함 판정, 가상 선분 교차 방향 판별)를 최소 코드로 익힙니다.

- **L1 단계의 필요성**: `L2_practice`의 `supervision` 고수준 API를 쓰기 전에, 침입·카운팅 이벤트가 실제로 어떤 기하 규칙으로 발생하고 경계 오탐이 생기는지 직접 이해하는 단계입니다.

## 1. 실행 흐름

```mermaid
flowchart LR
    T["01_trajectory_drawing.py"] --> P["02_roi_polygon_intrusion.py"]
    P --> L["03_line_crossing_counter.py"]
```

## 2. 스크립트 목록

| 파일 | 역할 | 주요 산출물 |
| :--- | :--- | :--- |
| [01_trajectory_drawing.py](./01_trajectory_drawing.py) | `deque(maxlen=30)` 궤적 버퍼 — 동선 가시화로 오추적 즉시 진단(단, 메모리 제한으로 장기 이력은 DB 저장 필요) | `output/ch07/01_trajectory_snapshot.png` |
| [02_roi_polygon_intrusion.py](./02_roi_polygon_intrusion.py) | `cv2.pointPolygonTest` 진입/이탈 이벤트 — 위험 구역 침입 경보 기초(단, 기준점·원근감 오류 시 오탐 주의) | `output/ch07/02_roi_intrusion_events.json`, `02_roi_intrusion_grid.png` |
| [03_line_crossing_counter.py](./03_line_crossing_counter.py) | 외적 부호 변화 IN/OUT 카운팅 — 중복 계수 방지(단, 경계 진동 시 중복 트리거 → 히스테리시스/`L2` 필요) | `output/ch07/03_line_crossing_events.json`, `03_line_crossing_grid.png` |

## 3. 실행 방법

```bash
python3 chapters/ch07_spatial_counting_app/L1_intro/01_trajectory_drawing.py
python3 chapters/ch07_spatial_counting_app/L1_intro/02_roi_polygon_intrusion.py
python3 chapters/ch07_spatial_counting_app/L1_intro/03_line_crossing_counter.py
```
