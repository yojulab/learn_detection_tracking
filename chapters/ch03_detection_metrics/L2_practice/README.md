# Ch.03 / L2_practice — mAP@50 평가 및 TP/FP/FN 오류 분석

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch03_detection_metrics.md](../../../docs/ch03_detection_metrics.md)

`ensure_dummy_data()`가 생성한 정답/예측 JSON 파일로 실무형 평가 리포트와 오탐·미탐 원인 분류를 수행합니다.

- **L2 단계의 필요성**: `L1_intro`의 단일 이미지 수식 검증을 데이터셋 단위(`mAP@50`)와 실패 원인(FP/FN) 분석으로 확장해 실제 모델 검수·납품 리포트에 활용할 수 있게 합니다.

## 1. 평가 파이프라인

```mermaid
flowchart LR
    GEN["ensure_dummy_data()"] --> JSON["gt_eval_targets/preds.json"]
    JSON --> MAP["map50_evaluator.py"]
    JSON --> ANA["confusion_fp_fn_analyzer.py"]
```

## 2. 파일 목록

| 파일 | 설명 | 산출물 |
| :--- | :--- | :--- |
| [map50_evaluator.py](./map50_evaluator.py) | 클래스별 AP@50 및 mAP@50 산출 — 납품 기준 정량 비교(단, IoU 0.50 고정이라 정밀 박스 오차에 관대) | `output/ch03_map50_report.json` |
| [confusion_fp_fn_analyzer.py](./confusion_fp_fn_analyzer.py) | Precision/Recall/F1·FP/FN 사유 분류 — 단일 숫자 지표의 진단 한계 극복(단, 개선을 위해선 Ch.4 커스텀 학습 필수) | `output/ch03_error_breakdown.json` |
