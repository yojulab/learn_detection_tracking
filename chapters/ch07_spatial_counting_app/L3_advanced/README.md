# Chapter 07 — L3_advanced (심화)

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch07_spatial_counting_app.md](../../../docs/ch07_spatial_counting_app.md)

`ThreadPoolExecutor`를 사용해 `logistics_mot.mp4`(CAM1)와 `logistics_cam2.mp4`(CAM2) 두 비디오 스트림을 병렬로 분석하고 단일 통합 JSON 이벤트 로그로 병합합니다.

- **L3 단계의 필요성**: `L2_practice`의 단일 스트림 루프는 실제 공장·물류센터의 수십 채널 CCTV를 순차 처리할 수 없습니다. 병렬 워커와 통합 이벤트 스키마로 운영 관제 아키텍처를 체험합니다.

## 1. 병렬 처리 구조

```mermaid
flowchart LR
    C1["logistics_mot.mp4 (CAM1)"] --> W1["Worker 1: ByteTrack + Zone/Line"]
    C2["logistics_cam2.mp4 (CAM2)"] --> W2["Worker 2: ByteTrack + Zone/Line"]
    W1 --> M["Unified JSON Log"]
    W2 --> M
```

## 2. 스크립트 및 산출물

| 항목 | 경로 | 설명 |
| :--- | :--- | :--- |
| 실행 스크립트 | [multi_stream_monitor.py](./multi_stream_monitor.py) | `ThreadPoolExecutor(max_workers=2)` 동시 처리 — 다채널 지연 개선(단, Python GIL·GPU 공유 병목 → 실운영 시 멀티프로세스·큐·배치 추론 전환) |
| 통합 로그 | `output/ch07/multi_stream_events.json` | 카메라별 요약 + 시간순 통합 이벤트 배열 |

## 3. 실행 방법

```bash
python3 chapters/ch07_spatial_counting_app/L3_advanced/multi_stream_monitor.py
```
