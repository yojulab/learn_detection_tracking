# Docker 실행 가이드 (`learn_vision_recognition`)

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
   각 챕터의 `lab_minimal.ipynb`를 열어 셀을 순서대로 실행합니다.
4. **데이터 재생성**
   ```bash
   ./run.sh exec app python -m shared.lecture_data
   ```

## 개별 챕터 실행 예시

```bash
./run.sh exec app python chapters/ch01_classic_transfer_classification/01_beginner.py
./run.sh exec app python chapters/ch01_classic_transfer_classification/02_expert.py
./run.sh exec app python chapters/ch02_classic_detection_unet_gradcam/02_expert.py
./run.sh exec app python chapters/ch03_modern_vit_anchorfree_map/02_expert.py
./run.sh exec app python chapters/ch04_modern_openvocab_sam_anomaly/02_expert.py
```

## 종료 및 문제 해결

- 컨테이너 종료: `./run.sh down`
- 볼륨 포함 재빌드: `./run.sh --profile app build --no-cache`
- `permission denied` 발생 시: `chmod +x dockers/run.sh`
