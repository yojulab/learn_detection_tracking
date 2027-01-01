# Ch.02 전이학습 & 파인튜닝 전략 해설

사전학습 비전 백본을 목표 도메인에 안정적으로 적응시키기 위한 핵심 전략을 정리합니다.

## 전략 선택 의사결정 흐름

```mermaid
flowchart TD
    START["목표 데이터 규모 확인"] --> SMALL["소규모 (수백 장 이하)"]
    START --> MID["중규모 (수천 장)"]
    START --> LARGE["대규모 (수만 장 이상)"]
    SMALL --> S1["Feature Extraction (Head만 학습)"]
    MID --> S2["Partial Unfreeze + Discriminative LR"]
    LARGE --> S3["Full Fine-tuning + Cosine 스케줄"]
```

## 전략별 장단점 비교

| 전략 | 학습 파라미터 | 과적합 위험 | 계산 비용 |
| :--- | :--- | :--- | :--- |
| Feature Extraction | 분류 헤드(`fc`)만 | 낮음 | 매우 낮음 |
| Partial Unfreeze | 상위 블록(`layer4`) + 헤드 | 중간 | 중간 |
| Full Fine-tuning | 전체 파라미터 | 높음(소규모 데이터) | 높음 |
| Weighted Loss + Sampler | 전체/일부 + 역빈도 가중치 | 중간 | 낮음(오버헤드 미미) |

## 실습 파일 바로가기

- 챕터 허브: [chapters/ch02_transfer_finetuning/README.md](../chapters/ch02_transfer_finetuning/README.md)
- L1 입문: [01_feature_extraction.py](../chapters/ch02_transfer_finetuning/L1_intro/01_feature_extraction.py), [02_layer_unfreezing.py](../chapters/ch02_transfer_finetuning/L1_intro/02_layer_unfreezing.py)
- L2 실습: [discriminative_lr_trainer.py](../chapters/ch02_transfer_finetuning/L2_practice/discriminative_lr_trainer.py), [freeze_schedule_benchmark.py](../chapters/ch02_transfer_finetuning/L2_practice/freeze_schedule_benchmark.py)
- L3 심화: [hf_trainer_imbalanced.py](../chapters/ch02_transfer_finetuning/L3_advanced/hf_trainer_imbalanced.py)
