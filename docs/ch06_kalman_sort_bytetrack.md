# Chapter 06 교안: Kalman Filter, SORT, ByteTrack & BoT-SORT

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 |
| :--- | :--- | :--- | :--- |
| **Kalman 2D + Hungarian** | 노이즈 있는 화물·차량 위치 안정화 및 1:1 매칭 | 위치 복사·탐욕 매칭의 교차 오매칭 → 등속 예측 + 전역 최적 할당 | 급가속·비선형 회전 시 등속 모델 오차 증가 |
| **ByteTrack (2단계 매칭)** | 부분 가림이 잦은 보행자·물류 컨베이어 추적 | SORT의 **저신뢰 가림 박스 탈락** → 고신뢰 1차 + 저신뢰 2차 매칭으로 ID 유지 | `track_buffer` 과대 시 배경 오탐 트랙 잔존 주의 |
| **BoT-SORT (GMC · Re-ID)** | 흔들리는 카메라·장기 가림 후 재등장 객체 식별 | 모션 기반 추적은 카메라 이동·장기 가림 취약 → GMC 보정 + Re-ID 결합 | Re-ID 연산 추가 비용 → FPS 예산에 맞춰 적용 결정 |

## 1. 학습 목표

- 등속도(Constant Velocity) 모델 기반 2D 칼만 필터의 상태 벡터(`[cx, cy, vx, vy]`)와 Predict/Update 공식을 실습으로 이해합니다.
- IoU 비용 행렬(`1 - IoU`)과 헝가리안 알고리즘(`scipy.optimize.linear_sum_assignment`)을 이용한 최적 1:1 데이터 연관을 구현합니다.
- 가림(Occlusion) 구간(`f=20..25`, 신뢰도 `0.25`)에서 SORT 대비 ByteTrack의 2단계 매칭이 왜 ID 유지에 유리한지 정량 비교합니다.
- BoT-SORT의 핵심 확장 요소인 GMC(Global Motion Compensation)와 Re-ID(외형 특징 코사인 유사도)를 이해하고 MOT 포맷 로그를 생성합니다.

## 2. 추적 알고리즘 진화 구조

```mermaid
flowchart LR
    KF["Kalman Filter (예측/보정)"] --> SORT["SORT (고신뢰 1단계 IoU 매칭)"]
    SORT --> BT["ByteTrack (고신뢰+저신뢰 2단계 매칭)"]
    BT --> BOT["BoT-SORT (GMC + Re-ID 결합)"]
```

## 3. 알고리즘 비교표

| 알고리즘 | 상태 추정 | 데이터 연관 | 저신뢰 탐지 활용 | 카메라 보정/외형 |
| :--- | :--- | :--- | :--- | :--- |
| SORT | Kalman Filter | 1단계 IoU + Hungarian | 미사용(`min_score` 미만 폐기) | 없음 |
| ByteTrack | Kalman Filter | 2단계 IoU + Hungarian | 미매칭 트랙에 재활용 | 없음 |
| BoT-SORT | Kalman Filter | 2단계 IoU + Re-ID 비용 | 미매칭 트랙에 재활용 | GMC + Re-ID 임베딩 |

## 4. 실습 파일 안내

| 단계 | 파일 | 핵심 내용 |
| :--- | :--- | :--- |
| L1 | [01_kalman_filter_2d.py](../chapters/ch06_kalman_sort_bytetrack/L1_intro/01_kalman_filter_2d.py) | 2D 노이즈 좌표 스무딩 및 RMSE 비교 |
| L1 | [02_hungarian_matching.py](../chapters/ch06_kalman_sort_bytetrack/L1_intro/02_hungarian_matching.py) | `linear_sum_assignment` 기반 1:1 매칭 히트맵 |
| L1 | [03_minimal_sort_tracker.py](../chapters/ch06_kalman_sort_bytetrack/L1_intro/03_minimal_sort_tracker.py) | `MinimalSORT` 영상 추적 그리드 생성 |
| L2 | [sort_vs_bytetrack_compare.py](../chapters/ch06_kalman_sort_bytetrack/L2_practice/sort_vs_bytetrack_compare.py) | 가림 구간 ID Switch 및 유지율 정량 비교 |
| L3 | [botsort_reid_tracker.py](../chapters/ch06_kalman_sort_bytetrack/L3_advanced/botsort_reid_tracker.py) | BoT-SORT YAML, GMC, HSV Re-ID, MOT TXT 로그 |

## 5. 다음 단계

- [Chapter 07 교안: 공간 분석 · 카운팅 & 다중 스트림 응용](./ch07_spatial_counting_app.md)
