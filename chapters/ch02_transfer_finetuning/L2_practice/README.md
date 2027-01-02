# Ch.02 / L2_practice — 차별적 학습률 및 Freeze 벤치마크

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch02_transfer_finetuning.md](../../../docs/ch02_transfer_finetuning.md)

백본과 분류 헤드에 서로 다른 학습률을 적용하는 방법과, 3가지 Freeze 스케줄의 학습 속도·파라미터 비율·손실을 비교합니다.

## 1. 파라미터 그룹 분리 흐름

```mermaid
flowchart LR
    OPT["AdamW Optimizer"] --> G1["backbone 그룹 (lr=1e-4)"]
    OPT --> G2["head(fc) 그룹 (lr=1e-3)"]
```

## 2. 파일 목록

| 파일 | 설명 | 산출물 |
| :--- | :--- | :--- |
| [discriminative_lr_trainer.py](./discriminative_lr_trainer.py) | 백본 저학습률 vs 헤드 고학습률 2 Epoch 학습 | `output/ch02_discriminative_lr_history.json` |
| [freeze_schedule_benchmark.py](./freeze_schedule_benchmark.py) | Frozen / Partial / Full 3종 1 Epoch CPU 비교 | `output/ch02_freeze_schedule_benchmark.json` |
