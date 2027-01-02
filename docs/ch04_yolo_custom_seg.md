# Ch.04 YOLO 커스텀 학습, 분할 & RT-DETR 비교 해설

실무 객체탐지 파이프라인에서 필수적인 YOLO 데이터셋 규약, MLflow SQLite 실험 추적, 인스턴스 분할 및 Transformer 기반 탐지기를 정리합니다.

## 기술 사용 이유 · 실무 업무 예시 · 한계와 보완

| 기술/기능 | 사용 이유 & 실무 업무 예시 | 이전 한계 → 본 기술 해결점 | 부족한 점(한계) & 보완 |
| :--- | :--- | :--- | :--- |
| **YOLO 커스텀 학습** | 공정 부품·안전모·차량 실시간 탐지 모델 구축 | 2-Stage 탐지기의 느린 추론 → 단일 단계 탐지 + 표준 `data.yaml` 파이프라인 | 라벨 좌표 범위 오류·불균형 시 학습 붕괴 → 무결성 검사 필수 |
| **MLflow SQLite 추적** | 모델 파라미터·가중치·mAP 버전 재현 및 협업 관리 | 폴더명 수동 관리 재현 실패 → SQLite 기반 자동 실험 기록 | 다중 사용자 동시 쓰기 한계 → 운영 시 원격 DB 서버 전환 |
| **YOLO-Seg / RT-DETR** | 결함 면적 측정(Seg), 밀집 객체 중복 억제(RT-DETR) | 사각 박스 면적 부족·NMS 병목 → 마스크 분할·NMS-free 어텐션 | RT-DETR 연산량 큼·단일 프레임 추론은 ID 미유지 → Ch.5 비디오 MOT |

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
