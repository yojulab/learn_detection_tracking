# Ch.03 객체탐지 평가지표 (IoU · NMS · AP · mAP@50)

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch03_detection_metrics.md](../../docs/ch03_detection_metrics.md)

객체탐지 모델의 품질을 정량화하는 핵심 알고리즘(IoU, NMS, Precision-Recall 곡선, AP, mAP@50)과 TP/FP/FN 오류 분석을 라이브러리 블랙박스 없이 직접 구현·검증합니다.

## 1. 챕터 학습 흐름

```mermaid
flowchart LR
    IOU["01 IoU 계산"] --> NMS["02 NMS 중복 제거"]
    NMS --> PR["03 PR 곡선 및 AP"]
    PR --> MAP["L2 mAP@50 평가기"]
    MAP --> ERR["L2 TP/FP/FN 오류 분석"]
```

## 2. 하위 구성

| 레벨 | 경로 | 핵심 내용 |
| :--- | :--- | :--- |
| `L1_intro` | [L1_intro/README.md](./L1_intro/README.md) | IoU 행렬, NMS 전후 비교 이미지, PR 곡선 저장 |
| `L2_practice` | [L2_practice/README.md](./L2_practice/README.md) | `gt_eval_*.json` 기반 mAP@50 평가 및 오류 분류 |
| `docs` | [ch03_detection_metrics.md](../../docs/ch03_detection_metrics.md) | 탐지 지표 수식 및 해석 가이드 |

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **IoU (Intersection over Union)** | 다중 부품·차량·보행자 박스 위치 정확도 정량 채점 | 분류 Accuracy는 위치 어긋남·배경 오탐을 측정 불가 → 예측·정답 박스 겹침 비율로 TP/FP 엄격 판정 | 두 박스가 완전히 분리되면 IoU=0으로 동일하게 취급(GIoU/CIoU 손실 보완) |
| **NMS (Non-Maximum Suppression)** | 동일 객체에 겹쳐 나온 중복 검출 박스 후처리 제거 | 원시 탐지 출력은 한 물체에 수십 개 중복 박스 생성 → 최고 신뢰도 박스 유지·중복 제거 | 밀집 보행자·적재 화물처럼 실제 겹친 객체까지 삭제될 수 있음(Soft-NMS·RT-DETR 검토) |
| **PR Curve · AP · mAP@50** | 고객사 납품 기준 합의 및 모델 버전 간 성능 비교 | 단일 임계값 F1만으로는 신뢰도 랭킹 품질 파악 불가 → 전 임계값 적분(AP)과 클래스 평균(mAP@50) | mAP@50은 박스 정밀 오차에 관대 → 정밀 위치가 중요하면 mAP@50:95·TP/FP/FN 분석 병행 |
