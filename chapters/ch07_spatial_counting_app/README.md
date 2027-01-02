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

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **궤적 버퍼 & 다각형 ROI 침입** | 위험 구역(로봇·지게차 동선) 작업자 침입 경보, 체류 감시 | 좌표 리스트만으로는 공간 위반 판단 불가 → `pointPolygonTest` 기반 진입/이탈 상태 판정 | 기준점(중심 vs 발밑) 선택 오류 시 원근감 오탐 → 보행자는 하단 중심점 사용 권장 |
| **가상선 In/Out 카운팅 & `supervision`** | 물류 컨베이어 수량 카운팅, 매장/출입구 양방향 유동 집계 | 프레임별 객체 수 합산은 중복 계수 → 선분 외적 부호 변화 기반 1회 통과 카운팅·라이브러리 표준화 | 선분 경계에서 박스가 떨리면 중복 트리거 → 히스테리시스·Cooldown 보완 필수 |
| **다중 스트림 병렬 모니터링** | 복수 CCTV(`CAM1`/`CAM2`) 통합 관제·이벤트 JSON 수집 | 단일 카메라 루프는 다채널 확장 시 처리 지연 폭증 → `ThreadPoolExecutor` 병렬 처리 및 통합 로그 | Python GIL·CPU 포화 한계 → 실운영 시 멀티프로세스·메시지 큐(Kafka/Redis)·GPU 배치 추론 확장 |

## 3. 관련 이론 문서

- [Ch.07 교안 및 해설](../../docs/ch07_spatial_counting_app.md)
