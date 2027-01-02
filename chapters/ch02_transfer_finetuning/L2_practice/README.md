# Ch.02 / L2_practice — 차별적 학습률 및 Freeze 벤치마크

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch02_transfer_finetuning.md](../../../docs/ch02_transfer_finetuning.md)

백본과 분류 헤드에 서로 다른 학습률을 적용하는 방법과, 3가지 Freeze 스케줄의 학습 속도·파라미터 비율·손실을 비교합니다.

- **L2 단계의 필요성**: `L1_intro`의 단순 동결/해제를 넘어, 사전학습 특징 파괴(Catastrophic Forgetting)를 막고 데이터 규모에 맞는 최적 해제 전략을 정량 근거로 선택하는 단계입니다.

## 1. 파라미터 그룹 분리 흐름

```mermaid
flowchart LR
    OPT["AdamW Optimizer"] --> G1["backbone 그룹 (lr=1e-4)"]
    OPT --> G2["head(fc) 그룹 (lr=1e-3)"]
```

## 2. 파일 목록

| 파일 | 설명 | 산출물 |
| :--- | :--- | :--- |
| [discriminative_lr_trainer.py](./discriminative_lr_trainer.py) | 백본 저학습률 vs 헤드 고학습률 학습 — 일반 특징 보존과 빠른 적응 동시 달성(단, LR 비율 과대/과소 시 수렴 불안정) | `output/ch02_discriminative_lr_history.json` |
| [freeze_schedule_benchmark.py](./freeze_schedule_benchmark.py) | Frozen/Partial/Full 3종 비교 — 감에 의존한 선택 한계 극복(단, 극심한 클래스 불균형 대응은 `L3` 필요) | `output/ch02_freeze_schedule_benchmark.json` |
