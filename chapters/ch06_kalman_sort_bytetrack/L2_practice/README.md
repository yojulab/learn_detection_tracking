# Chapter 06 — L2_practice (실습)

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch06_kalman_sort_bytetrack.md](../../../docs/ch06_kalman_sort_bytetrack.md)

`frame_detections.json`의 가림 구간(`f=20..25`, `worker` 신뢰도 `0.25`)에서 단일 임계값 기반 `MinimalSORT`와 2단계 매칭 기반 `MinimalByteTrack`의 ID Switch 및 유지율을 비교합니다.

- **L2 단계의 필요성**: `L1_intro`의 `MinimalSORT`는 가림으로 신뢰도가 급락한 박스를 즉시 버려 ID가 끊깁니다. 2단계 매칭(ByteTrack)이 같은 데이터에서 실제로 ID를 얼마나 복원하는지 정량 검증합니다.

## 1. 비교 아키텍처

```mermaid
flowchart LR
    D["frame_detections.json"] --> S["MinimalSORT (min_score=0.45)"]
    D --> B["MinimalByteTrack (high=0.5, low=0.1)"]
    S --> R["sort_vs_bytetrack_report.json"]
    B --> R
```

## 2. 스크립트 및 산출물

| 항목 | 경로 | 설명 |
| :--- | :--- | :--- |
| 실행 스크립트 | [sort_vs_bytetrack_compare.py](./sort_vs_bytetrack_compare.py) | 고유 ID·ID 스위치·가림 재현율 비교 — SORT 한계 극복 입증(단, 카메라 흔들림·장기 가림은 `L3` 보완) |
| JSON 리포트 | `output/ch06/sort_vs_bytetrack_report.json` | 정량 비교 수치 저장 |
| 비교 차트 | `output/ch06/sort_vs_bytetrack_compare.png` | 프레임별 활성 트랙 수 및 막대 그래프 |

## 3. 실행 방법

```bash
python3 chapters/ch06_kalman_sort_bytetrack/L2_practice/sort_vs_bytetrack_compare.py
```
