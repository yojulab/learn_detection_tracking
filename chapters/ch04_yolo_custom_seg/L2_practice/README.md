# Ch.04 / L2_practice — MLflow 실험 추적 및 데이터셋 무결성 검사

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch04_yolo_custom_seg.md](../../../docs/ch04_yolo_custom_seg.md)

커스텀 YOLO 학습의 재현성을 위한 MLflow SQLite 실험 추적과 학습 전 필수 데이터 품질 검사를 구현합니다.

## 1. MLOps 학습 점검 흐름

```mermaid
flowchart LR
    SAN["yolo_dataset_sanity_checker.py"] --> YAML["검증 통과 데이터셋"]
    YAML --> TRN["yolo_mlflow_trainer.py"]
    TRN --> DB["output/mlflow/mlflow.db"]
```

## 2. 파일 목록

| 파일 | 설명 | 산출물 |
| :--- | :--- | :--- |
| [yolo_mlflow_trainer.py](./yolo_mlflow_trainer.py) | `get_mlflow_sqlite_uri()` 연동 파라미터/메트릭 기록 | `output/mlflow/mlflow.db` |
| [yolo_dataset_sanity_checker.py](./yolo_dataset_sanity_checker.py) | 누락 라벨, `[0, 1]` 범위, 클래스 분포 점검 | `output/ch04_dataset_sanity_report.json` |
