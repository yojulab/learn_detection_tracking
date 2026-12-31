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

## 데이터셋 (`data/`)

모든 실습은 100% 오프라인·결정론적(`seed=42`) 커밋 데이터셋을 사용합니다. 상세 스키마는 [data/README.md](./data/README.md)를 참고하세요.

- `data/features/pretrained_backbone_feats.npz` — 다층 사전학습 특징과 불균형 3클래스 라벨(180샘플)
- `data/detection/industrial_parts_scenes.npz` & `data/detection/gt_annotations.json` — 64×64 RGB 산업 부품 8장, GT 박스 및 픽셀 마스크
- `data/anomaly/wafer_patches.npz` — PatchCore 정상 메모리 뱅크(100) 및 정상/결함 테스트 패치(24/24)
- `data/outputs/` — 실행 산출물 (`ch01_transfer_report.json`, `ch02_gradcam_unet.png`, `ch03_vit_map.json`, `ch04_patchcore_sam.png`, Git 제외)

데이터 재생성: `python -m shared.lecture_data`

## 4가지 실행 모드

1. **Docker 실행**
   ```bash
   cd dockers
   ./run.sh --profile app up -d --build
   ./run.sh exec app pytest chapters -v
   ```
2. **로컬 직접 실행 (`PYTHONPATH` 불필요)**
   ```bash
   python chapters/ch01_classic_transfer_classification/01_beginner.py
   python chapters/ch01_classic_transfer_classification/02_expert.py
   ```
3. **VS Code / Notebook 실행**
   각 챕터의 `lab_minimal.ipynb`를 열어 입문(`01_beginner.py`)과 심화(`02_expert.py`) 결과를 한 화면에서 비교합니다.
4. **자동 테스트 (`pytest`)**
   ```bash
   pytest chapters -v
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

<!-- PART-DOCKER-GUIDE:START -->
> **파트 공통 Docker 안내 (`part2_dl_app`)**: 상세 가이드는 [`dockers/README.md`](./dockers/README.md)를 참고하세요.

```bash
# PART2 공통 컨테이너 (part2_dl_app)가 이미 실행 중이면 재빌드 없이 clone으로 추가
cd learn_computervision/dockers   # 또는 현재 저장소 dockers/
./run.sh clone learn_vision_recognition
./run.sh test learn_vision_recognition
```
<!-- PART-DOCKER-GUIDE:END -->
