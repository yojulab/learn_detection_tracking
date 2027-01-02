# Ch.04 YOLO 커스텀 학습, 분할 & RT-DETR 비교

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch04_yolo_custom_seg.md](../../docs/ch04_yolo_custom_seg.md)

Ultralytics `yolo11n`, `yolo11n-seg`, `rtdetr-l` 아키텍처를 오프라인 안전 환경에서 로드하여 데이터셋 검증, 1 Epoch 최소 학습, MLflow SQLite 실험 추적, 인스턴스 분할 및 Transformer 탐지기 비교까지 실습합니다.

## 1. 챕터 학습 흐름

```mermaid
flowchart LR
    L1["L1_intro: 추론 / YAML / 1-Epoch 학습"] --> L2["L2_practice: 무결성 검사 / MLflow 추적"]
    L2 --> L3["L3_advanced: YOLO-Seg vs RT-DETR"]
    L3 --> DOC["docs/ch04_yolo_custom_seg.md"]
```

## 2. 하위 구성

| 레벨 | 경로 | 핵심 내용 |
| :--- | :--- | :--- |
| `L1_intro` | [L1_intro/README.md](./L1_intro/README.md) | 기본 추론, `data.yaml` 검증, 1 Epoch CPU 학습 |
| `L2_practice` | [L2_practice/README.md](./L2_practice/README.md) | MLflow SQLite 연동, 라벨 정규화 무결성 검사 |
| `L3_advanced` | [L3_advanced/README.md](./L3_advanced/README.md) | `yolo11n-seg` vs `rtdetr-l` 지연시간/파라미터 비교 |
| `docs` | [ch04_yolo_custom_seg.md](../../docs/ch04_yolo_custom_seg.md) | YOLO/RT-DETR 아키텍처 및 데이터 규칙 해설 |
