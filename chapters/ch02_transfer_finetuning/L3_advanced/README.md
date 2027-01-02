# Ch.02 / L3_advanced — 불균형 데이터셋 대응 트레이너

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch02_transfer_finetuning.md](../../../docs/ch02_transfer_finetuning.md)

정상 샘플이 압도적으로 많은 산업 결함 데이터 환경에서 소수 클래스 재현율을 높이기 위한 `WeightedRandomSampler`와 가중 교차 엔트로피 손실을 결합합니다.

- **L3 단계의 필요성**: `L2_practice`의 균형 가정 학습은 실제 공정(정상 99% vs 불량 1%)에서 정상 편향 예측으로 실패합니다. 운영 배포 전 희귀 불량 Recall을 끌어올리는 심화 단계입니다.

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
| [hf_trainer_imbalanced.py](./hf_trainer_imbalanced.py) | HF Trainer `compute_loss` + 샘플러 결합 — 희귀 불량 누락 방지(단, 과도한 가중치는 정상 오탐 FP 증가 및 위치 파악 불가 → Ch.3 탐지 지표) | `output/ch02_imbalanced_trainer_report.json` |
