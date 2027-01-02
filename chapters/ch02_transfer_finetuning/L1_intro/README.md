# Ch.02 / L1_intro — 동결 및 점진적 해제 입문

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch02_transfer_finetuning.md](../../../docs/ch02_transfer_finetuning.md)

사전학습 백본을 동결해 분류 헤드만 학습하는 방법과 상위 블록부터 단계적으로 해제하는 방법을 익힙니다.

- **L1 단계의 필요성**: 처음부터 학습 시 소량 불량 데이터에서 과적합이 발생하는 문제를 `requires_grad` 제어만으로 직접 체감하고, `L2_practice` 차등 학습률 설계의 토대를 마련합니다.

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
| [01_feature_extraction.py](./01_feature_extraction.py) | `fc` 제외 전체 동결 후 1스텝 역전파 — 소량 데이터 빠른 베이스라인 확보(단, 도메인 차이가 크면 표현력 한계) | `requires_grad=False` |
| [02_layer_unfreezing.py](./02_layer_unfreezing.py) | 4단계 Unfreezing 학습 가능 파라미터 비율 확인 — 동결 한계를 넘어 점진 적응(단, 동일 LR 적용 시 초기 특징 파괴 주의 → `L2`) | 접두사 기반 파라미터 제어 |
