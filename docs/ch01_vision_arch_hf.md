# Ch.01 비전 아키텍처 & Hugging Face 파이프라인 해설

본 문서는 Chapter 1의 이론 배경과 오프라인 안전 실습 설계를 정리합니다.

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 |
| :--- | :--- | :--- | :--- |
| **CNN(ResNet·MobileNet·ConvNeXt) / ViT** | 제조 외관 분류 서버(고정밀) vs 엣지 카메라(저지연) 백본 선정 | 수작업 특징(HOG/SIFT)의 조명·각도 취약성 → 합성곱·패치 어텐션 자동 특징 추출 | ViT는 소량 데이터에서 귀납 편향이 약해 과적합 위험 → Ch.2 전이학습 필수 |
| **Hugging Face `pipeline`** | 신규 비전 PoC·사전 검증 시 빠른 추론 프로토타이핑 | 모델별 전/후처리 파편화 → 단일 API로 분류·탐지 즉시 호출 | 래퍼 오버헤드로 초저지연 스트림에 불리 → 운영 시 ONNX/TensorRT 전환 |
| **`timm` 백본 벤치마크** | 목표 FPS·VRAM 예산에 맞는 백본 후보 정량 비교 | 파라미터 수만 보고 선택 시 실제 지연 오판 → 실측 latency·Top-K 검증 | 오프라인 `pretrained=False` 실습은 속도 비교용이며 정확도는 Ch.2에서 검증 |

## 아키텍처 진화 흐름

```mermaid
flowchart LR
    RES["ResNet (잔차 합성곱)"] --> MOB["MobileNetV3 (경량 역잔차)"]
    MOB --> CNX["ConvNeXt (현대적 CNN)"]
    CNX --> VIT["ViT / YOLOS (패치 어텐션)"]
```

## 대표 백본 특성 비교

| 백본 | 핵심 연산 | 귀납적 편향(Inductive Bias) | 적합한 환경 |
| :--- | :--- | :--- | :--- |
| `resnet18` | 3x3 잔차 Conv | 높음 (지역성·평행이동 등변) | 표준 베이스라인·소규모 데이터 |
| `mobilenet_v3_small` | Depthwise Separable Conv | 높음 | 엣지/CPU 실시간 추론 |
| `convnext_tiny` | 7x7 Depthwise + LayerNorm | 중간~높음 | 고성능 범용 비전 백본 |
| `vit_tiny_patch16_224` | Multi-Head Self-Attention | 낮음 (전역 문맥) | 대규모 사전학습·전이학습 |

## 실습 파일 바로가기

- 챕터 허브: [chapters/ch01_vision_arch_hf/README.md](../chapters/ch01_vision_arch_hf/README.md)
- L1 입문: [01_cnn_vit_overview.py](../chapters/ch01_vision_arch_hf/L1_intro/01_cnn_vit_overview.py), [02_hf_image_classification.py](../chapters/ch01_vision_arch_hf/L1_intro/02_hf_image_classification.py), [03_hf_object_detection.py](../chapters/ch01_vision_arch_hf/L1_intro/03_hf_object_detection.py)
- L2 실습: [timm_backbone_benchmark.py](../chapters/ch01_vision_arch_hf/L2_practice/timm_backbone_benchmark.py), [classification_workflow.py](../chapters/ch01_vision_arch_hf/L2_practice/classification_workflow.py)

## 오프라인 안전 설계 포인트

1. `shared.model_hub.build_hf_classification_pipeline()` 및 `build_hf_detection_pipeline()`은 `hub_model=None`일 때 외부 다운로드 없이 초경량 `ViTConfig`/`YolosConfig` 인스턴스를 구성합니다.
2. `timm_backbone_benchmark.py`는 `pretrained=False` 기본값을 사용해 네트워크 차단 환경에서도 즉시 파라미터 수와 CPU 지연시간을 측정할 수 있습니다.
