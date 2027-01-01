# Ch.04 YOLO 커스텀 학습, 분할 & RT-DETR 비교 해설

실무 객체탐지 파이프라인에서 필수적인 YOLO 데이터셋 규약, MLflow SQLite 실험 추적, 인스턴스 분할 및 Transformer 기반 탐지기를 정리합니다.

## 커스텀 학습 워크플로우

```mermaid
flowchart TD
    D["yolo_mini_dataset/data.yaml"] --> V["무결성 검사 (라벨 누락 / [0,1] 범위)"]
    V --> T["YOLO11n CPU 학습 (exist_ok=True)"]
    T --> M["MLflow SQLite 추적 (mlflow.db)"]
    T --> C["YOLO-Seg / RT-DETR 비교"]
```

## 모델 비교 요약

| 모델 | 작업 | 핵심 특징 | 적합 시나리오 |
| :--- | :--- | :--- | :--- |
| `yolo11n` | Object Detection | 초경량 CNN, 고속 추론 | 엣지·실시간 다중 객체 탐지 |
| `yolo11n-seg` | Instance Segmentation | 박스 + 픽셀 단위 마스크 동시 예측 | 면적·외곽선 측정이 필요한 검사 |
| `rtdetr-l` | Object Detection (DETR) | NMS 불필요 Transformer 구조 | 밀집·가림 환경, 고정밀 탐지 |

## 실습 파일 바로가기

- 챕터 허브: [chapters/ch04_yolo_custom_seg/README.md](../chapters/ch04_yolo_custom_seg/README.md)
- L1 입문: [01_yolo_inference_basic.py](../chapters/ch04_yolo_custom_seg/L1_intro/01_yolo_inference_basic.py), [02_yolo_dataset_yaml.py](../chapters/ch04_yolo_custom_seg/L1_intro/02_yolo_dataset_yaml.py), [03_yolo_train_minimal.py](../chapters/ch04_yolo_custom_seg/L1_intro/03_yolo_train_minimal.py)
- L2 실습: [yolo_mlflow_trainer.py](../chapters/ch04_yolo_custom_seg/L2_practice/yolo_mlflow_trainer.py), [yolo_dataset_sanity_checker.py](../chapters/ch04_yolo_custom_seg/L2_practice/yolo_dataset_sanity_checker.py)
- L3 심화: [yolo_seg_and_rtdetr_compare.py](../chapters/ch04_yolo_custom_seg/L3_advanced/yolo_seg_and_rtdetr_compare.py)
