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

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **Kalman 2D + Hungarian 매칭** | 노이즈 섞인 컨베이어 화물·차량 위치 안정화 및 1:1 ID 할당 | 직전 프레임 위치 복사·탐욕 매칭은 교차/지터 시 오매칭 → 등속 예측 + 전역 최소 비용 할당 | 급가속·비선형 회전 객체에서는 등속 모델 오차 증가 |
| **SORT vs ByteTrack (2단계 매칭)** | 부분 가림(Occlusion)이 잦은 보행자·물류 박스 ID 유지 | SORT는 저신뢰 가림 박스를 폐기해 ID 끊김·Switch 발생 → 고신뢰 1차 후 저신뢰 2차 매칭으로 트랙 복원 | 저신뢰 배경 오탐이 오래 남지 않도록 `track_buffer`·임계값 튜닝 필요 |
| **BoT-SORT (GMC · Re-ID)** | 흔들리는 카메라·장기 가림 후 재등장 객체 동일성 유지 | 모션(IoU) 기반 ByteTrack은 카메라 패닝·장기 가림에서 취약 → 글로벌 모션 보정(GMC) + 외형(Re-ID) 결합 | Re-ID 임베딩 연산 추가 비용 → 실시간 FPS 예산에 맞춰 ON/OFF 결정 |

## 3. 관련 이론 문서

- [Ch.06 교안 및 해설](../../docs/ch06_kalman_sort_bytetrack.md)
