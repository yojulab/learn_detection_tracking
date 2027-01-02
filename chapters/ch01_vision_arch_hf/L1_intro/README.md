# Ch.01 / L1_intro — 아키텍처 입문 및 HF 파이프라인

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch01_vision_arch_hf.md](../../../docs/ch01_vision_arch_hf.md)

`# %%` 셀 단위로 실행할 수 있는 입문 스크립트 모음입니다. CNN/ViT의 파라미터 규모와 Hugging Face 이미지 분류·객체탐지 파이프라인 인터페이스를 확인합니다.

## 1. 실행 흐름

```mermaid
flowchart TD
    S1["01_cnn_vit_overview.py (CNN vs ViT)"] --> S2["02_hf_image_classification.py (ViT 분류)"]
    S2 --> S3["03_hf_object_detection.py (YOLOS 탐지)"]
```

## 2. 파일 목록

| 파일 | 설명 | 핵심 API |
| :--- | :--- | :--- |
| [01_cnn_vit_overview.py](./01_cnn_vit_overview.py) | ResNet-18, MobileNetV3-S, 경량 ViT 파라미터/출력 비교 | `load_torchvision_or_timm_backbone` |
| [02_hf_image_classification.py](./02_hf_image_classification.py) | 합성 결함 이미지에 대한 HF 이미지 분류 추론 | `build_hf_classification_pipeline` |
| [03_hf_object_detection.py](./03_hf_object_detection.py) | 합성 물류 장면에 대한 HF 객체탐지 및 박스 시각화 저장 | `build_hf_detection_pipeline` |
