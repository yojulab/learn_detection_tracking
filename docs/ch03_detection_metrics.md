# Ch.03 객체탐지 평가지표 해설 (IoU · NMS · AP · mAP@50)

분류 정확도와 달리 객체탐지는 위치 정확도(Localization)와 중복 제거(NMS)까지 함께 평가해야 합니다.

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
