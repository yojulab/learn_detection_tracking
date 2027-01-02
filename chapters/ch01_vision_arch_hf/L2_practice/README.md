# Ch.01 / L2_practice — 백본 벤치마크 및 표준 분류 워크플로우

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch01_vision_arch_hf.md](../../../docs/ch01_vision_arch_hf.md)

실무 모델 선택을 위한 백본 4종 CPU 벤치마크와 `load -> preprocess -> infer -> Top-K JSON` 표준 파이프라인을 구현합니다.

- **L2 단계의 필요성**: `L1_intro`의 단일 실행 확인을 넘어, 실제 서비스 배포 기준(지연시간·표준 JSON 출력)에 맞춰 모델 후보를 정량 비교하고 재사용 모듈로 정형화합니다.

## 1. 워크플로우

```mermaid
flowchart LR
    LOAD["이미지 로드/생성"] --> PREP["Resize + Normalize"]
    PREP --> INFER["Backbone 추론"]
    INFER --> JSON["Top-K / 벤치마크 JSON 저장"]
```

## 2. 파일 목록

| 파일 | 설명 | 주요 산출물 |
| :--- | :--- | :--- |
| [timm_backbone_benchmark.py](./timm_backbone_benchmark.py) | ResNet/MobileNet/ConvNeXt/ViT 파라미터·지연시간 실측 — 파라미터 수 추정 한계를 극복(단, GPU 배치 처리·ONNX 양자화 수치는 별도 측정 필요) | `output/ch01_backbone_benchmark.json` |
| [classification_workflow.py](./classification_workflow.py) | 전처리→Softmax Top-K JSON 직렬화 — API 연동 가능한 표준 출력 확보(단, 범용 가중치 한계로 현장 클래스는 Ch.2 전이학습 필요) | `output/ch01_classification_topk.json` |
