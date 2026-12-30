# Part 2-3. 전이학습 & 비전·객체인식 (Vision Recognition)

오프라인 NumPy/SciPy/Pillow 기반 전이학습·객체탐지·분할·ViT·Open-Vocab·이상탐지 실습 저장소

> 전이학습 분류부터 탐지/분할/Grad-CAM, ViT/CLIP/COCO mAP, Open-Vocab/SAM/PatchCore까지 오프라인 구현

## 전체 커리큘럼 아키텍처

```mermaid
flowchart LR
    CH01["ch01: 전이학습 · F1 · ROC-AUC"] --> CH02["ch02: NMS · U-Net · Grad-CAM"]
    CH02 --> CH03["ch03: ViT · FPN · COCO mAP"]
    CH03 --> CH04["ch04: Open-Vocab · SAM · PatchCore"]
```

## Docker 3단계 빠른 시작

```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app pytest chapters -v
```

## 학습 모드 가이드 (`01_beginner.py` / `02_expert.py` / `lab_minimal.ipynb`)

- **`01_beginner.py`**: 40~70줄 내외의 최소 동작 코드로 핵심 알고리즘 직관을 빠르게 익힙니다.
- **`02_expert.py`**: Pydantic 설정 검증, 벡터화/배치 처리, 정량 평가 지표 및 예외 처리가 포함된 실무형 구현입니다.
- **`lab_minimal.ipynb`**: 입문과 심화 실행 결과를 한 화면에서 비교하는 경량 노트북입니다.

## 챕터 구성

| 번호 | 디렉터리 | 주제 |
| --- | --- | --- |
| `ch01` | [ch01_classic_transfer_classification](./chapters/ch01_classic_transfer_classification/README.md) | 전이학습 분류(Freeze vs Fine-tune) 및 불균형 평가 지표 |
| `ch02` | [ch02_classic_detection_unet_gradcam](./chapters/ch02_classic_detection_unet_gradcam/README.md) | 앵커 탐지/Soft-NMS, U-Net 분할 및 Grad-CAM 오류 분석 |
| `ch03` | [ch03_modern_vit_anchorfree_map](./chapters/ch03_modern_vit_anchorfree_map/README.md) | Vision Transformer(ViT), FPN/Center-ness 및 COCO mAP 평가 |
| `ch04` | [ch04_modern_openvocab_sam_anomaly](./chapters/ch04_modern_openvocab_sam_anomaly/README.md) | Open-Vocabulary 탐지, SAM 프롬프트 디코딩 및 PatchCore 이상탐지 |
