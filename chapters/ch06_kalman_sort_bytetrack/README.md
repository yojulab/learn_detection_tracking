# Chapter 06. Kalman Filter, SORT, ByteTrack & BoT-SORT

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch06_kalman_sort_bytetrack.md](../../docs/ch06_kalman_sort_bytetrack.md)

다중 객체 추적(MOT)의 수학적 핵심인 칼만 필터와 헝가리안 매칭부터, 가림(Occlusion) 구간에 강한 ByteTrack, 카메라 보정(GMC)과 외형 재식별(Re-ID)을 결합한 BoT-SORT 개념까지 단계적으로 구현합니다.

## 1. 학습 파이프라인

```mermaid
flowchart LR
    L1["L1_intro: Kalman · Hungarian · MinimalSORT"] --> L2["L2_practice: SORT vs ByteTrack (f=20..25)"]
    L2 --> L3["L3_advanced: BoT-SORT YAML · GMC · Re-ID"]
```

## 2. 하위 모듈 구성

| 단계 | 디렉터리 | 핵심 스크립트 | 설명 |
| :--- | :--- | :--- | :--- |
| 입문 | [L1_intro](./L1_intro/README.md) | `01_kalman_filter_2d.py`, `02_hungarian_matching.py`, `03_minimal_sort_tracker.py` | 2D 상태 추정, `linear_sum_assignment` 매칭, 최소 SORT 구현 |
| 실습 | [L2_practice](./L2_practice/README.md) | `sort_vs_bytetrack_compare.py` | 가림 구간 ID Switch 및 유지율 정량 비교 |
| 심화 | [L3_advanced](./L3_advanced/README.md) | `botsort_reid_tracker.py` | BoT-SORT YAML 설정, 위상 상관 GMC, HSV Re-ID, MOT 로그 출력 |

## 3. 관련 이론 문서

- [Ch.06 교안 및 해설](../../docs/ch06_kalman_sort_bytetrack.md)
