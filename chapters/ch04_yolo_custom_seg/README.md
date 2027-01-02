# Ch.04 YOLO 커스텀 학습, 분할 & RT-DETR 비교

> 상위 허브: [chapters/README.md](../README.md) | 상세 교안: [docs/ch04_yolo_custom_seg.md](../../docs/ch04_yolo_custom_seg.md)

Ultralytics `yolo11n`, `yolo11n-seg`, `rtdetr-l` 아키텍처를 오프라인 안전 환경에서 로드하여 데이터셋 검증, 1 Epoch 최소 학습, MLflow SQLite 실험 추적, 인스턴스 분할 및 Transformer 탐지기 비교까지 실습합니다.

## 1. 챕터 학습 흐름

```mermaid
flowchart LR
    L1["L1_intro: 추론 / YAML / 1-Epoch 학습"] --> L2["L2_practice: 무결성 검사 / MLflow 추적"]
    L2 --> L3["L3_advanced: YOLO-Seg vs RT-DETR"]
    L3 --> DOC["docs/ch04_yolo_custom_seg.md"]
```

## 2. 하위 구성

| 레벨 | 경로 | 핵심 내용 |
| :--- | :--- | :--- |
| `L1_intro` | [L1_intro/README.md](./L1_intro/README.md) | 기본 추론, `data.yaml` 검증, 1 Epoch CPU 학습 |
| `L2_practice` | [L2_practice/README.md](./L2_practice/README.md) | MLflow SQLite 연동, 라벨 정규화 무결성 검사 |
| `L3_advanced` | [L3_advanced/README.md](./L3_advanced/README.md) | `yolo11n-seg` vs `rtdetr-l` 지연시간/파라미터 비교 |
| `docs` | [ch04_yolo_custom_seg.md](../../docs/ch04_yolo_custom_seg.md) | YOLO/RT-DETR 아키텍처 및 데이터 규칙 해설 |

### 왜 배우는가 · 현업 적용 예시 · 이전 한계와 해결

| 기법/기능 | 사용 이유 & 업무 예시 | 이전 방식의 한계 → 해결점 | 부족한 점(주의/보완) |
| :--- | :--- | :--- | :--- |
| **YOLO 커스텀 학습 & `data.yaml`** | 공장 부품·안전모·차량 실시간 탐지 모델 구축 | 2-Stage 탐지기(R-CNN 계열)의 느린 추론 → 단일 단계 탐지와 표준 라벨 파이프라인으로 실시간화 | 라벨 좌표 정규화(0~1) 오류나 클래스 불균형 시 학습 붕괴 → 무결성 검사 필수 |
| **MLflow SQLite 실험 추적** | 하이퍼파라미터·가중치·mAP 버전 재현 및 협업 관리 | 폴더명(`exp_final_2`) 수동 관리는 재현 불가 → 파라미터·지표·아티팩트 자동 로깅 | 단일 SQLite 파일은 다중 사용자 동시 쓰기에 한계 → 운영 시 원격 DB 서버 전환 |
| **YOLO-Seg vs RT-DETR** | 결함 면적·윤곽 산출(Seg), 밀집 객체 중복 억제(RT-DETR) | 사각 박스만으로는 비정형 결함 면적 부족, NMS 후처리 병목 → 마스크 분할과 NMS-free 트랜스포머 도입 | RT-DETR-L은 파라미터·메모리가 커 엣지 배포 시 경량화·양자화 검토 필요 |
