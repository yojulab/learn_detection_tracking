# ch04. RT-DETR 헝가리안 매칭, Open-Vocab, SAM 디코더 및 PatchCore 이상탐지

- **사용 데이터**: `data/anomaly/wafer_patches.npz`
- **핵심 내용**: RT-DETR 헝가리안 이분 매칭 비용, Open-Vocab 텍스트-영역 온도 보정 스코어링, SAM point/box 프롬프트 마스크 디코더, PatchCore Coreset AUROC 이상탐지
- **산출물**: `data/outputs/ch04_patchcore_sam.png` (PIL 시각화)

## 4가지 실행 모드

```bash
# 1) Docker
cd dockers && ./run.sh exec app python chapters/ch04_modern_openvocab_sam_anomaly/02_expert.py
# 2) 로컬 직접 실행 (PYTHONPATH 불필요)
python chapters/ch04_modern_openvocab_sam_anomaly/01_beginner.py
python chapters/ch04_modern_openvocab_sam_anomaly/02_expert.py
# 3) VS Code / Notebook: lab_minimal.ipynb
# 4) pytest
pytest chapters/ch04_modern_openvocab_sam_anomaly -v
```
