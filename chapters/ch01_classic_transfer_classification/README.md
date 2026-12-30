# ch01. 전이학습 분류 (Freeze vs Partial Unfreeze vs Full Fine-tune)

- **사용 데이터**: `data/features/pretrained_backbone_feats.npz`
- **핵심 내용**: Freeze(Linear Probe) vs Partial Unfreeze vs Full Fine-tune 비교, Confusion Matrix, Macro-F1, OvR ROC-AUC
- **산출물**: `data/outputs/ch01_transfer_report.json`

## 4가지 실행 모드

```bash
# 1) Docker
cd dockers && ./run.sh exec app python chapters/ch01_classic_transfer_classification/02_expert.py
# 2) 로컬 직접 실행 (PYTHONPATH 불필요)
python chapters/ch01_classic_transfer_classification/01_beginner.py
python chapters/ch01_classic_transfer_classification/02_expert.py
# 3) VS Code / Notebook: lab_minimal.ipynb
# 4) pytest
pytest chapters/ch01_classic_transfer_classification -v
```
