# Chapter 06 — L1_intro (입문)

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch06_kalman_sort_bytetrack.md](../../../docs/ch06_kalman_sort_bytetrack.md)

2D 칼만 필터의 예측/보정(Predict/Update) 루프, 헝가리안 알고리즘 기반 IoU 최적 매칭, 두 요소를 결합한 `MinimalSORT` 트래커를 차례대로 확인합니다.

- **L1 단계의 필요성**: `L2_practice`의 ByteTrack 비교와 `L3_advanced` BoT-SORT 확장에 앞서, 모션 예측·최적 1:1 할당이 왜 단순 IoU 매칭의 한계를 극복하는지 수식 단위로 확인합니다.

## 1. 실행 흐름

```mermaid
flowchart LR
    K["01_kalman_filter_2d.py"] --> H["02_hungarian_matching.py"]
    H --> S["03_minimal_sort_tracker.py"]
```

## 2. 스크립트 목록

| 파일 | 역할 | 주요 산출물 |
| :--- | :--- | :--- |
| [01_kalman_filter_2d.py](./01_kalman_filter_2d.py) | 노이즈 2D 좌표 스무딩·RMSE 비교 — 검출 지터 완화(단, 급가속·비선형 움직임에는 오차 증가) | `output/ch06/01_kalman_smoothing.png` |
| [02_hungarian_matching.py](./02_hungarian_matching.py) | `1 - IoU` 비용 행렬 최적 1:1 할당 — 탐욕 매칭 충돌 해결(단, 외형 정보 미반영으로 교차 시 취약) | `output/ch06/02_hungarian_matching.png` |
| [03_minimal_sort_tracker.py](./03_minimal_sort_tracker.py) | `MinimalSORT` 추적 그리드 — 실시간 경량 MOT 확보(단, 저신뢰 가림 박스 탈락으로 ID Switch 발생 → `L2`) | `output/ch06/03_minimal_sort_grid.png` |

## 3. 실행 방법

```bash
python3 chapters/ch06_kalman_sort_bytetrack/L1_intro/01_kalman_filter_2d.py
python3 chapters/ch06_kalman_sort_bytetrack/L1_intro/02_hungarian_matching.py
python3 chapters/ch06_kalman_sort_bytetrack/L1_intro/03_minimal_sort_tracker.py
```
