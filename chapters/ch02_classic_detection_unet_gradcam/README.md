# ch02. Selective Search 후보영역, Soft-NMS, U-Net 분할 및 Grad-CAM

- **사용 데이터**: `data/detection/industrial_parts_scenes.npz`, `data/detection/gt_annotations.json`
- **핵심 내용**: 슈퍼픽셀 병합 기반 Selective Search 스타일 후보영역, Anchor/IoU/Greedy vs Gaussian Soft-NMS, U-Net skip fusion & Dice/IoU loss, Grad-CAM 히트맵
- **산출물**: `data/outputs/ch02_gradcam_unet.png` (PIL 시각화)

## 4가지 실행 모드

```bash
# 1) Docker
cd dockers && ./run.sh exec app python chapters/ch02_classic_detection_unet_gradcam/02_expert.py
# 2) 로컬 직접 실행 (PYTHONPATH 불필요)
python chapters/ch02_classic_detection_unet_gradcam/01_beginner.py
python chapters/ch02_classic_detection_unet_gradcam/02_expert.py
# 3) VS Code / Notebook: lab_minimal.ipynb
# 4) pytest
pytest chapters/ch02_classic_detection_unet_gradcam -v
```
