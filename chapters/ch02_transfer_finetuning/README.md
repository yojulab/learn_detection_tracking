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

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **Freeze (Feature Extraction)** | 수십~수백 장 소량 불량(반도체·배터리) 초기 베이스라인 학습 | 처음부터 학습 시 소량 데이터 심각한 과적합 → 사전학습 백본 동결 후 헤드만 학습 | 현장 도메인이 ImageNet과 크게 다르면(X-ray·미세 스크래치) 표현력 부족 |
| **Layer Unfreezing & 차등 LR** | 도메인 특화 특징 적응이 필요한 외관 검사 정밀 튜닝 | 전체 동일 큰 LR 적용 시 초기 일반 특징 파괴(Catastrophic Forgetting) → 상위 계층 해제·계층별 차등 LR | 과도한 해제는 여전히 과적합 위험 → 조기 종료·증강·Validation 추적 필수 |
| **불균형 Sampler + 가중 손실** | 정상 99% vs 불량 1% 공정·의료 희귀 클래스 검출 | 일반 Cross-Entropy는 정상만 예측해도 높은 Accuracy 달성 → 오버샘플링과 클래스 가중 손실로 불량 Recall 개선 | 가중치가 과하면 정상 오탐(FP) 급증 → Precision-Recall 균형 점검(Ch.3 연결) |
