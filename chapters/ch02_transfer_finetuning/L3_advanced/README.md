# Ch.02 / L3_advanced — 불균형 데이터셋 대응 트레이너

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch02_transfer_finetuning.md](../../../docs/ch02_transfer_finetuning.md)

정상 샘플이 압도적으로 많은 산업 결함 데이터 환경에서 소수 클래스 재현율을 높이기 위한 `WeightedRandomSampler`와 가중 교차 엔트로피 손실을 결합합니다.

## 1. 불균형 대응 파이프라인

```mermaid
flowchart LR
    DIST["불균형 분포 (30 : 6 : 4)"] --> W["역빈도 클래스 가중치 계산"]
    W --> SAMP["WeightedRandomSampler 배치 균형화"]
    W --> LOSS["Class-Weighted CrossEntropyLoss"]
```

## 2. 파일 목록

| 파일 | 설명 | 산출물 |
| :--- | :--- | :--- |
| [hf_trainer_imbalanced.py](./hf_trainer_imbalanced.py) | HF Trainer 호환 `compute_loss` + 샘플러 학습 | `output/ch02_imbalanced_trainer_report.json` |
