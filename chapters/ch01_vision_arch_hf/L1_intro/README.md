# Ch.01 / L1_intro — 아키텍처 입문 및 HF 파이프라인

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch01_vision_arch_hf.md](../../../docs/ch01_vision_arch_hf.md)

`# %%` 셀 단위로 실행할 수 있는 입문 스크립트 모음입니다. CNN/ViT의 파라미터 규모와 Hugging Face 이미지 분류·객체탐지 파이프라인 인터페이스를 확인합니다.

- **L1 단계의 필요성**: `L2_practice` 벤치마크·모듈화로 넘어가기 전, 복잡한 공통 래퍼 없이 각 비전 아키텍처와 HF `pipeline`의 입출력 규격을 직관적으로 검증하는 단계입니다.

## 1. 실행 흐름

```mermaid
flowchart TD
    S1["01_cnn_vit_overview.py (CNN vs ViT)"] --> S2["02_hf_image_classification.py (ViT 분류)"]
    S2 --> S3["03_hf_object_detection.py (YOLOS 탐지)"]
```

## 2. 파일 목록

| 파일 | 설명 | 핵심 API |
| :--- | :--- | :--- |
| [01_cnn_vit_overview.py](./01_cnn_vit_overview.py) | ResNet-18, MobileNetV3-S, 경량 ViT 파라미터/출력 비교 — 목적(서버 vs 엣지)별 백본 선택 직관 확보(단, 파라미터만으로 실제 FPS는 단정 불가 → `L2` 벤치마크) | `load_torchvision_or_timm_backbone` |
| [02_hf_image_classification.py](./02_hf_image_classification.py) | 합성 결함 이미지 HF 분류 추론 — 전처리 파편화 없이 단일 인터페이스로 빠른 PoC 검증(단, 오프라인 경량 가중치라 실제 정확도는 Ch.2 전이학습 필요) | `build_hf_classification_pipeline` |
| [03_hf_object_detection.py](./03_hf_object_detection.py) | 합성 물류 장면 HF 객체탐지·박스 저장 — 분류가 못 주는 위치 좌표 확보(단, 중복 박스·지표 검증은 Ch.3 IoU/NMS/mAP 필수) | `build_hf_detection_pipeline` |
