# Ch.02 / L1_intro — 동결 및 점진적 해제 입문

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch02_transfer_finetuning.md](../../../docs/ch02_transfer_finetuning.md)

사전학습 백본을 동결해 분류 헤드만 학습하는 방법과 상위 블록부터 단계적으로 해제하는 방법을 익힙니다.

## 1. 단계별 해제 흐름

```mermaid
flowchart TD
    F1["Stage 1: fc만 학습 (Feature Extraction)"] --> F2["Stage 2: layer4 + fc"]
    F2 --> F3["Stage 3: layer3 + layer4 + fc"]
    F3 --> F4["Stage 4: 전체 미세조정 (Full Fine-tuning)"]
```

## 2. 파일 목록

| 파일 | 설명 | 핵심 포인트 |
| :--- | :--- | :--- |
| [01_feature_extraction.py](./01_feature_extraction.py) | `fc` 제외 전체 동결 후 1스텝 역전파 확인 | `requires_grad=False` |
| [02_layer_unfreezing.py](./02_layer_unfreezing.py) | 4단계 Unfreezing 별 학습 가능 파라미터 비율 출력 | 접두사 기반 파라미터 제어 |
