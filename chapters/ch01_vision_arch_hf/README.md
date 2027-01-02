# Ch.01 비전 아키텍처 & Hugging Face 파이프라인

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch01_vision_arch_hf.md](../../docs/ch01_vision_arch_hf.md)

CNN(ResNet, MobileNet, ConvNeXt)과 Vision Transformer(ViT)의 구조적 차이를 이해하고, 오프라인 안전 환경에서 Hugging Face `pipeline`과 `timm`/`torchvision` 백본 벤치마크를 수행합니다.

## 1. 챕터 학습 흐름

```mermaid
flowchart LR
    L1["L1_intro: CNN/ViT 개요 및 HF Pipeline"] --> L2["L2_practice: 백본 벤치마크 및 Top-K JSON"]
    L2 --> DOC["docs/ch01_vision_arch_hf.md 이론 정리"]
```

## 2. 하위 구성 및 산출물

| 레벨 | 경로 | 핵심 내용 |
| :--- | :--- | :--- |
| `L1_intro` | [L1_intro/README.md](./L1_intro/README.md) | CNN vs ViT 파라미터 비교, HF 분류/탐지 파이프라인 |
| `L2_practice` | [L2_practice/README.md](./L2_practice/README.md) | 4종 백본 지연시간 벤치마크, Top-K 분류 워크플로우 |
| `docs` | [ch01_vision_arch_hf.md](../../docs/ch01_vision_arch_hf.md) | 아키텍처 비교 및 실습 설계 해설 |

## 3. 공통 실행 규칙

- 모든 스크립트는 `PYTHONPATH` 없이 저장소 루트에서 단독 실행됩니다.
- 오프라인 안전 기본값(`pretrained=False`, 초경량 `ViTConfig`/`YolosConfig`)을 사용합니다.
