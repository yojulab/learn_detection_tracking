# 공통 모듈 허브 (`shared/`)

> 상위 루트: [README.md](../README.md) | 실습 코드 허브: [chapters/README.md](../chapters/README.md)

탐지·추적 챕터 전반에서 재사용하는 경로/시드 설정, 시각화, 지표/트래커 수학 코어, 오프라인 모델 허브입니다.

- **공통 모듈 분리 이유**: 챕터마다 경로·IoU/NMS/mAP 수식·시각화·모델 로더를 중복 구현하면 수치 불일치와 유지보수 비용이 발생하므로, 단일 신뢰 원천(Single Source of Truth)으로 모듈화해 `L2_practice/`·`L3_advanced/`에서 실무형으로 재사용합니다.
- **실무 전환 시 한계**: `metrics_core.py`와 `model_hub.py`는 오프라인 교육·CPU 호환·최소 의존성에 맞춰 설계된 경량 코어입니다. 대규모 프로덕션 서빙에서는 `torchmetrics`/`pycocotools`, DeepSORT/Re-ID 임베딩 DB, ONNX/TensorRT 추론 엔진, 분산 MLflow Tracking Server로 교체가 필요합니다.

## 1. 모듈 의존 구조

```mermaid
flowchart LR
    CH["chapters/ch0X"] --> CFG["config.py"]
    CH --> DRW["draw_utils.py"]
    CH --> MET["metrics_core.py"]
    CH --> HUB["model_hub.py"]
```

## 2. 모듈 목록

| 모듈 | 주요 심볼 | 역할 |
| :--- | :--- | :--- |
| [config.py](config.py) | `DUMMY_DIR`, `OUTPUT_DIR`, `get_device`, `get_mlflow_sqlite_uri`, `ensure_dummy_data` | 경로/MLflow SQLite/더미 데이터 자동 보장 |
| [draw_utils.py](draw_utils.py) | `draw_detection_boxes`, `draw_tracks_and_trajectories`, `draw_polygon_zone`, `draw_line_zone` | 박스·ID·궤적·ROI 시각화 헬퍼 |
| [metrics_core.py](metrics_core.py) | `compute_iou_xyxy`, `nms_numpy`, `evaluate_map50`, `MinimalSORT`, `MinimalByteTrack` | 순수 NumPy/SciPy 지표 및 트래커 코어 |
| [model_hub.py](model_hub.py) | `load_torchvision_or_timm_backbone`, `build_hf_classification_pipeline`, `load_yolo_model` | 오프라인 안전 경량 모델 로더 |
