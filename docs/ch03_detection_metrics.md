# Ch.03 객체탐지 평가지표 해설 (IoU · NMS · AP · mAP@50)

분류 정확도와 달리 객체탐지는 위치 정확도(Localization)와 중복 제거(NMS)까지 함께 평가해야 합니다.

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 |
| :--- | :--- | :--- | :--- |
| **IoU** | 다중 부품·차량·보행자 박스 위치 정확도 정량 채점 | 분류 Accuracy는 위치 오차·배경 오탐 평가 불가 → 겹침 비율 판정 | 미겹침 시 모두 0으로 동일 → 학습 손실은 GIoU/CIoU 사용 |
| **NMS** | 동일 객체 중복 예측 박스 제거 후처리 | 원시 탐지 출력은 한 물체에 수십 개 중복 박스 → 최고 신뢰도 유지·제거 | 밀집 객체·적재 화물에서 인접 박스 오삭제 가능 → Soft-NMS/RT-DETR 검토 |
| **PR Curve · AP · mAP@50** | 모델 버전 비교 및 고객사 납품 품질 기준 합의 | 단일 임계값 F1은 랭킹 품질 파악 불가 → 전 구간 적분·클래스 평균 | IoU=0.50 고정은 정밀 위치에 관대 → mAP@50:95·TP/FP/FN 분석 병행 |

## 지표 산출 흐름

```mermaid
flowchart TD
    DET["예측 박스 + 신뢰도"] --> NMS["NMS 중복 억제 (IoU 임계값)"]
    NMS --> MATCH["GT와 1:1 매칭 (IoU >= 0.5)"]
    MATCH --> TPFP["TP / FP / FN 집계"]
    TPFP --> PR["Precision-Recall 곡선 및 보간 AP"]
    PR --> MAP["클래스 평균 mAP@50"]
```

## 핵심 지표 요약

| 지표 | 수식/정의 | 해석 포인트 |
| :--- | :--- | :--- |
| IoU | `교집합 면적 / 합집합 면적` | 0.5 이상이면 보통 TP 후보 |
| NMS | 최고 신뢰도 박스 유지 후 겹침 박스 제거 | 중복 탐지 억제 |
| Precision | `TP / (TP + FP)` | 오탐(False Alarm) 억제 능력 |
| Recall | `TP / (TP + FN)` | 미탐(Missed Object) 최소화 능력 |
| mAP@50 | IoU=0.5 기준 클래스별 AP 평균 | 탐지 모델 대표 종합 지표 |

## 실습 파일 바로가기

- 챕터 허브: [chapters/ch03_detection_metrics/README.md](../chapters/ch03_detection_metrics/README.md)
- L1 입문: [01_iou_calculation.py](../chapters/ch03_detection_metrics/L1_intro/01_iou_calculation.py), [02_nms_algorithm.py](../chapters/ch03_detection_metrics/L1_intro/02_nms_algorithm.py), [03_pr_curve_ap.py](../chapters/ch03_detection_metrics/L1_intro/03_pr_curve_ap.py)
- L2 실습: [map50_evaluator.py](../chapters/ch03_detection_metrics/L2_practice/map50_evaluator.py), [confusion_fp_fn_analyzer.py](../chapters/ch03_detection_metrics/L2_practice/confusion_fp_fn_analyzer.py)
