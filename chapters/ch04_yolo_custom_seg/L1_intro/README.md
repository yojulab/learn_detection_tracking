# Ch.04 / L1_intro — YOLO 기본 추론, YAML 검증 및 최소 학습

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch04_yolo_custom_seg.md](../../../docs/ch04_yolo_custom_seg.md)

`load_yolo_model("detect")`를 사용해 더미 물류 데이터셋으로 추론·검증·1 Epoch CPU 학습을 수행합니다.

## 1. 실행 순서

```mermaid
flowchart LR
    S1["01_yolo_inference_basic.py"] --> S2["02_yolo_dataset_yaml.py"]
    S2 --> S3["03_yolo_train_minimal.py"]
```

## 2. 파일 목록

| 파일 | 설명 | 산출물 |
| :--- | :--- | :--- |
| [01_yolo_inference_basic.py](./01_yolo_inference_basic.py) | `val_00.jpg` 추론 및 시각화 저장 | `output/ch04_yolo_basic_preview.jpg` |
| [02_yolo_dataset_yaml.py](./02_yolo_dataset_yaml.py) | `data.yaml` 필수 키/경로/클래스 수 검증 | 콘솔 출력 |
| [03_yolo_train_minimal.py](./03_yolo_train_minimal.py) | 1 Epoch CPU 커스텀 학습 | `output/yolo_runs/ch04_minimal/` |
