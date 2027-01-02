# Ch.02 전이학습 & 파인튜닝 전략

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch02_transfer_finetuning.md](../../docs/ch02_transfer_finetuning.md)

백본 동결(Feature Extraction), 점진적 계층 해제(Layer Unfreezing), 차별적 학습률(Discriminative LR), 그리고 불균형 결함 데이터셋 대응 기법을 다룹니다.

## 1. 챕터 학습 흐름

```mermaid
flowchart LR
    L1["L1_intro: Freeze 및 Unfreeze"] --> L2["L2_practice: 차별적 LR 및 스케줄 비교"]
    L2 --> L3["L3_advanced: 불균형 데이터 트레이너"]
    L3 --> DOC["docs/ch02_transfer_finetuning.md"]
```

## 2. 하위 구성

| 레벨 | 경로 | 핵심 주제 |
| :--- | :--- | :--- |
| `L1_intro` | [L1_intro/README.md](./L1_intro/README.md) | Feature Extraction, 단계별 Layer Unfreezing |
| `L2_practice` | [L2_practice/README.md](./L2_practice/README.md) | Discriminative LR, Freeze 스케줄 3종 벤치마크 |
| `L3_advanced` | [L3_advanced/README.md](./L3_advanced/README.md) | WeightedRandomSampler + 가중 손실 트레이너 |
| `docs` | [ch02_transfer_finetuning.md](../../docs/ch02_transfer_finetuning.md) | 전이학습 전략 비교 해설 |
