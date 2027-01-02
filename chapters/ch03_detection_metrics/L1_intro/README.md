# Ch.03 / L1_intro — IoU, NMS, PR/AP 핵심 알고리즘

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch03_detection_metrics.md](../../../docs/ch03_detection_metrics.md)

`shared.metrics_core`의 NumPy 구현체를 활용해 객체탐지 평가지표의 수학적 원리를 실습합니다.

- **L1 단계의 필요성**: `L2_practice`의 자동 평가 리포트 결과를 제대로 해석하려면, 먼저 라이브러리 블랙박스 내부의 IoU·NMS·PR/AP 수식을 직접 눈으로 확인해야 합니다.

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
| [01_iou_calculation.py](./01_iou_calculation.py) | 4가지 겹침 사례 IoU·벡터화 행렬 — Accuracy의 위치 평가 불가 한계 극복(단, 미겹침 시 모두 0으로 동일) | 콘솔 출력 |
| [02_nms_algorithm.py](./02_nms_algorithm.py) | 중복 박스 NMS 제거·전후 비교 — 중복 검출 제거(단, 밀집 객체에서 실제 인접 박스 오삭제 위험) | `output/ch03_nms_before_after.png` |
| [03_pr_curve_ap.py](./03_pr_curve_ap.py) | Precision-Recall 곡선 및 AP — 단일 임계값 한계 극복(단, 클래스 간 종합 비교는 `L2` mAP@50 필요) | `output/ch03_pr_curve.png` |
