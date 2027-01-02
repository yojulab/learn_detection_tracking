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

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **CNN(ResNet·MobileNet) vs ViT** | 제조 외관 분류 서버(고정밀) vs 엣지 카메라(저지연) 백본 선정 | 수작업 특징(HOG/SIFT)의 조명·각도 취약성 → 계층형 합성곱·패치 어텐션으로 자동 특징 학습 | ViT는 대량 데이터가 없으면 귀납 편향이 약해 소량에서 불리(Ch.2 전이학습 필수) |
| **Hugging Face `pipeline`** | 신규 비전 PoC·사전 점검 시 빠른 추론 프로토타이핑 | 모델별 전처리·후처리 코드 파편화 → `pipeline()` 단일 인터페이스로 분류/탐지 즉시 실행 | 추론 래퍼 오버헤드가 있어 대규모 실시간 스트림에는 최적화 런타임(ONNX/TRT) 필요 |
| **`timm` 백본 벤치마크** | 목표 FPS·VRAM 예산에 맞는 백본 4종 정량 비교 | 파라미터 수만 보고 모델을 선택하면 실제 지연시간 예측 실패 → 실측 latency·Top-K JSON 검증 | 오프라인 `pretrained=False` 실습 수치는 상대 속도 비교용이며 정확도는 Ch.2에서 검증 |

## 3. 공통 실행 규칙

- 모든 스크립트는 `PYTHONPATH` 없이 저장소 루트에서 단독 실행됩니다.
- 오프라인 안전 기본값(`pretrained=False`, 초경량 `ViTConfig`/`YolosConfig`)을 사용합니다.
