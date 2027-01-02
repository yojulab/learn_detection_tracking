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
