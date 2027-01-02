# Chapter 07 교안: 공간 분석 · 카운팅 & 다중 스트림 응용

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 |
| :--- | :--- | :--- | :--- |
| **궤적 버퍼 & 다각형 ROI** | 위험 구역(로봇·지게차) 작업자 침입 관제·동선 진단 | 좌표 리스트만으로는 공간 위반 미산출 → `pointPolygonTest` 진입/이탈 판정 | 기준점(발밑 vs 중심) 오류 시 원근감 오탐 주의 |
| **가상선 카운팅 & `supervision`** | 물류 컨베이어 수량 카운팅·출입구 양방향 집계 | 프레임별 객체 수 합산은 중복 계수 → 외적 부호 기반 1회 통과 카운팅 | 선분 경계 떨림 시 중복 트리거 → 히스테리시스·Cooldown 필요 |
| **다중 스트림 병렬 모니터링** | 복수 CCTV(`CAM1`/`CAM2`) 통합 관제·JSON 경보 | 단일 루프는 다채널 확장 시 지연 폭증 → `ThreadPoolExecutor` 병렬 처리 | Python GIL 한계 → 운영 시 멀티프로세스·메시지 큐·GPU 배치 추론 확장 |

## 1. 학습 목표

- `collections.deque(maxlen=N)` 버퍼로 객체별 이동 궤적(Polyline)을 메모리 누수 없이 관리하고 시각화합니다.
- 다각형 ROI 침입 판정(`cv2.pointPolygonTest`)과 가상 선분 외적 부호 기반 In/Out 방향 카운팅을 구현합니다.
- 실무 표준 라이브러리인 `supervision`의 `PolygonZone`, `LineZone` API를 추적 결과에 연동해 구조화된 JSON 이벤트를 저장합니다.
- `ThreadPoolExecutor`로 복수 카메라 스트림을 병렬 분석하고 단일 통합 이벤트 로그로 병합합니다.

## 2. 공간 이벤트 처리 파이프라인

```mermaid
flowchart LR
    VID["Multi-Camera Streams"] --> TRK["MinimalByteTrack"]
    TRK --> TRAJ["Trajectory deque"]
    TRK --> POLY["PolygonZone (침입/점유)"]
    TRK --> LINE["LineZone (IN/OUT 카운팅)"]
    POLY --> LOG["Unified JSON Event Log"]
    LINE --> LOG
```

## 3. 공간 분석 기법 비교

| 기법 | 기준 좌표(Anchor) | 핵심 연산 | 주요 응용 사례 |
| :--- | :--- | :--- | :--- |
| 궤적 버퍼 | Bottom-Center | `deque(maxlen=N)` + `cv2.polylines` | 동선 히트맵, 체류 경로 시각화 |
| 다각형 ROI | Bottom-Center | `cv2.pointPolygonTest` / `sv.PolygonZone` | 위험 구역 침입 경보, 재실 인원 |
| 가상 선분 교차 | Box Center | 외적 부호 전이 / `sv.LineZone` | 출입문 In/Out 통행량 집계 |

## 4. 실습 파일 안내

| 단계 | 파일 | 핵심 내용 |
| :--- | :--- | :--- |
| L1 | [01_trajectory_drawing.py](../chapters/ch07_spatial_counting_app/L1_intro/01_trajectory_drawing.py) | 트랙 ID별 궤적 버퍼 및 스냅샷 PNG 저장 |
| L1 | [02_roi_polygon_intrusion.py](../chapters/ch07_spatial_counting_app/L1_intro/02_roi_polygon_intrusion.py) | 다각형 ROI 진입/이탈 이벤트 로깅 |
| L1 | [03_line_crossing_counter.py](../chapters/ch07_spatial_counting_app/L1_intro/03_line_crossing_counter.py) | 수직 가상 선분 IN/OUT 방향 카운터 |
| L2 | [supervision_zone_monitor.py](../chapters/ch07_spatial_counting_app/L2_practice/supervision_zone_monitor.py) | 실제 `supervision` 존/라인 API 연동 |
| L3 | [multi_stream_monitor.py](../chapters/ch07_spatial_counting_app/L3_advanced/multi_stream_monitor.py) | `ThreadPoolExecutor` 기반 2채널 병렬 모니터링 |
