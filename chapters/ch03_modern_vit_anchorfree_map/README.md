# ch03. DINOv2 정렬, Swin W-MSA, timm 백본 선택, FPN 및 COCO mAP

- **사용 데이터**: `data/detection/industrial_parts_scenes.npz`, `data/detection/gt_annotations.json`
- **핵심 내용**: DINOv2 자기증류 패치 정렬 손실, Swin 윈도우/시프티드 윈도우 어텐션(`W-MSA`), `timm` 스타일 백본 스펙 선택기, FPN + FCOS Center-ness, 101-point COCO `mAP@50` & `mAP@50:95`
- **산출물**: `data/outputs/ch03_vit_map.json`

## 4가지 실행 모드

```bash
# 1) Docker
cd dockers && ./run.sh exec app python chapters/ch03_modern_vit_anchorfree_map/02_expert.py
# 2) 로컬 직접 실행 (PYTHONPATH 불필요)
python chapters/ch03_modern_vit_anchorfree_map/01_beginner.py
python chapters/ch03_modern_vit_anchorfree_map/02_expert.py
# 3) VS Code / Notebook: lab_minimal.ipynb
# 4) pytest
pytest chapters/ch03_modern_vit_anchorfree_map -v
```
