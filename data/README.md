# Dataset Assets (`learn_vision_recognition`)

모든 실습 데이터는 100% 오프라인·결정론적(`seed=42`)으로 생성되어 저장소에 커밋되어 있습니다.

## 파일 목록 및 구조

| 경로 | 포맷 | 형상 / 규모 | 사용 챕터 | 설명 |
| --- | --- | --- | --- | --- |
| `features/pretrained_backbone_feats.npz` | NPZ | `raw_inputs: (180, 8)`, `layer_mid: (180, 16)`, `layer_top: (180, 12)`, `labels: (180,)` | `ch01` | 다층 사전학습 특징과 불균형 3클래스(100/55/25) 라벨 |
| `detection/industrial_parts_scenes.npz` | NPZ | `images: (8, 64, 64, 3)`, `masks: (8, 64, 64)` | `ch02`, `ch03` | 64×64 RGB 산업 부품 8장 및 픽셀 분할 마스크 |
| `detection/gt_annotations.json` | JSON | 8개 씬 × `bbox_xyxy`, `class_id`, `class_name` | `ch02`, `ch03` | 객체 탐지 정답 바운딩 박스 어노테이션 |
| `anomaly/wafer_patches.npz` | NPZ | `normal_bank: (100, 16)`, `test_normal: (24, 16)`, `test_defect: (24, 16)` | `ch04` | PatchCore 정상 메모리 뱅크 및 정상/결함 테스트 패치 |
| `outputs/` | *(gitignored)* | 런타임 산출물 | 전체 | `ch01_transfer_report.json`, `ch02_gradcam_unet.png`, `ch03_vit_map.json`, `ch04_patchcore_sam.png` |

## 재생성 명령

```bash
python -m shared.lecture_data
```
