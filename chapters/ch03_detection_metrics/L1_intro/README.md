# Ch.03 / L1_intro — IoU, NMS, PR/AP 핵심 알고리즘

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch03_detection_metrics.md](../../../docs/ch03_detection_metrics.md)

`shared.metrics_core`의 NumPy 구현체를 활용해 객체탐지 평가지표의 수학적 원리를 실습합니다.

## 1. 알고리즘 연결 구조

```mermaid
flowchart LR
    B["예측/정답 박스"] --> I["compute_iou_xyxy"]
    I --> N["nms_numpy"]
    N --> P["compute_pr_ap"]
```

## 2. 파일 목록

| 파일 | 설명 | 산출물 |
| :--- | :--- | :--- |
| [01_iou_calculation.py](./01_iou_calculation.py) | 4가지 겹침 사례 IoU 및 벡터화 IoU 행렬 계산 | 콘솔 출력 |
| [02_nms_algorithm.py](./02_nms_algorithm.py) | 중복 박스 NMS 제거 및 전후 비교 그리드 저장 | `output/ch03_nms_before_after.png` |
| [03_pr_curve_ap.py](./03_pr_curve_ap.py) | Precision-Recall 곡선 시각화 및 AP 계산 | `output/ch03_pr_curve.png` |
