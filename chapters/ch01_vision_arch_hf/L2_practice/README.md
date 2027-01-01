# Ch.01 / L2_practice — 백본 벤치마크 및 표준 분류 워크플로우

실무 모델 선택을 위한 백본 4종 CPU 벤치마크와 `load -> preprocess -> infer -> Top-K JSON` 표준 파이프라인을 구현합니다.

## 워크플로우

```mermaid
flowchart LR
    LOAD["이미지 로드/생성"] --> PREP["Resize + Normalize"]
    PREP --> INFER["Backbone 추론"]
    INFER --> JSON["Top-K / 벤치마크 JSON 저장"]
```

## 파일 목록

| 파일 | 설명 | 주요 산출물 |
| :--- | :--- | :--- |
| [timm_backbone_benchmark.py](./timm_backbone_benchmark.py) | ResNet, MobileNet, ConvNeXt, ViT 파라미터/지연시간 측정 | `output/ch01_backbone_benchmark.json` |
| [classification_workflow.py](./classification_workflow.py) | 전처리부터 Softmax Top-K JSON 직렬화까지 엔드투엔드 구현 | `output/ch01_classification_topk.json` |
