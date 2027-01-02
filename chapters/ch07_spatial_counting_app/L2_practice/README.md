# Chapter 07 — L2_practice (실습)

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch07_spatial_counting_app.md](../../../docs/ch07_spatial_counting_app.md)

`supervision` 라이브러리의 `Detections`, `PolygonZone`, `LineZone` API를 `logistics_mot.mp4`와 `frame_detections.json`에 적용하여 구역 점유 및 통과 이벤트를 JSON 로그와 스냅샷으로 저장합니다.

- **L2 단계의 필요성**: `L1_intro`의 수작업 기하 판정 코드를 직접 유지보수하면 경계 엣지 케이스·시각화 비용이 커집니다. 검증된 표준 라이브러리로 생산성·안정성을 높이고 `L3` 병렬 확장을 준비합니다.

## 1. Supervision 이벤트 파이프라인

```mermaid
flowchart LR
    TRK["MinimalByteTrack"] --> DET["sv.Detections"]
    DET --> PZ["sv.PolygonZone"]
    DET --> LZ["sv.LineZone"]
    PZ --> JSON["supervision_zone_events.json"]
    LZ --> JSON
```

## 2. 스크립트 및 산출물

| 항목 | 경로 | 설명 |
| :--- | :--- | :--- |
| 실행 스크립트 | [supervision_zone_monitor.py](./supervision_zone_monitor.py) | `supervision` 존/라인 표준 API 연동 — 수작업 코드 중복 제거(단, 단일 카메라 처리 한계 → `L3` 다중 스트림) |
| JSON 로그 | `output/ch07/supervision_zone_events.json` | 최대 점유 수, IN/OUT 카운트, 이벤트 배열 |
| 스냅샷 PNG | `output/ch07/supervision_zone_snapshot.png` | `F:28` 구역/라인/트랙 시각화 |

## 3. 실행 방법

```bash
python3 chapters/ch07_spatial_counting_app/L2_practice/supervision_zone_monitor.py
```
