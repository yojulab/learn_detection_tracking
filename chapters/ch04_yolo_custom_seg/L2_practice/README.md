# Ch.04 / L2_practice — MLflow 실험 추적 및 데이터셋 무결성 검사

> 상위 챕터: [../README.md](../README.md) | 상세 교안: [../../../docs/ch04_yolo_custom_seg.md](../../../docs/ch04_yolo_custom_seg.md)

커스텀 YOLO 학습의 재현성을 위한 MLflow SQLite 실험 추적과 학습 전 필수 데이터 품질 검사를 구현합니다.

- **L2 단계의 필요성**: `L1_intro`의 1회성 학습 실행은 팀 협업·재현·품질 보증이 불가능합니다. 학습 전 데이터 결함 차단과 실험 이력 자동 기록으로 실무 MLOps 기반을 갖춥니다.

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
| [yolo_mlflow_trainer.py](./yolo_mlflow_trainer.py) | MLflow SQLite 파라미터·메트릭 로깅 — 수동 폴더 관리 한계 극복(단, 단일 SQLite는 다중 동시 쓰기 한계 → 운영 DB 서버 전환) | `output/mlflow/mlflow.db` |
| [yolo_dataset_sanity_checker.py](./yolo_dataset_sanity_checker.py) | 누락 라벨·`[0,1]` 범위·분포 점검 — 잘못된 좌표로 인한 학습 붕괴 차단(단, 의미적 오라벨링은 사람 검수 필요) | `output/ch04_dataset_sanity_report.json` |
