# Ch.03 / L2_practice — mAP@50 평가 및 TP/FP/FN 오류 분석

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch03_detection_metrics.md](../../../docs/ch03_detection_metrics.md)

`ensure_dummy_data()`가 생성한 정답/예측 JSON 파일로 실무형 평가 리포트와 오탐·미탐 원인 분류를 수행합니다.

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
| [map50_evaluator.py](./map50_evaluator.py) | 클래스별 AP@50 및 전체 mAP@50 산출 | `output/ch03_map50_report.json` |
| [confusion_fp_fn_analyzer.py](./confusion_fp_fn_analyzer.py) | Precision/Recall/F1 및 FP/FN 사유 분류 JSON | `output/ch03_error_breakdown.json` |
